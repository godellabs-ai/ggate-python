#!/usr/bin/env bash
# Build, verify, checksum, and upload Python SDK release assets to a GitHub release.
#
# Expected assets (matching existing godellabs-ai/ggate-python releases):
#   - ggate-<version>-py3-none-any.whl
#   - ggate-<version>.tar.gz
#   - SHA256SUMS
set -euo pipefail

CALLER_PWD="$(pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_REPO="godellabs-ai/ggate-python"

STAGE_DIR=""
TEST_GGATE_HOME=""

cleanup() {
  if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
  if [ -n "$TEST_GGATE_HOME" ] && [ -d "$TEST_GGATE_HOME" ]; then
    rm -rf "$TEST_GGATE_HOME"
  fi
}
trap cleanup EXIT

log() {
  printf '==> %s\n' "$*"
}

warn() {
  printf 'WARNING: %s\n' "$*" >&2
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: scripts/release-assets.sh [options] <release-tag>

Build Python wheel and source distribution packages, verify embedded versions
and SHA256SUMS, and upload the assets to a GitHub release.

Arguments:
  <release-tag>          Release tag or version (e.g. v0.8.0 or 0.8.0; normalized to v<version>)

Options:
  --repo OWNER/REPO      GitHub repository (default: inferred from origin, else godellabs-ai/ggate-python)
  --out-dir DIR          Copy generated assets and SHA256SUMS into DIR
  --build-only           Build and verify assets locally without uploading (default --out-dir: dist/release-<tag>)
  --dry-run              Run tests, build, verify, and print planned GitHub upload without modifying GitHub
  --skip-tests           Skip pytest validation before packaging
  --create               Create the GitHub release if it does not already exist
  --draft                When used with --create, create the release as a draft
  --prerelease           When used with --create, mark the release as a prerelease
  --target REF           When used with --create, target commit/branch for the release tag
  --title TITLE          When used with --create, release title (default: <release-tag>)
  --notes TEXT           When used with --create, release body text
  --notes-file PATH      When used with --create, read release body from PATH
  --generate-notes       When used with --create, auto-generate release notes (default if no notes given)
  -h, --help             Show this help message
EOF
}

resolve_caller_path() {
  local p="$1"
  if [[ "$p" = /* ]]; then
    printf '%s\n' "$p"
  else
    printf '%s/%s\n' "$CALLER_PWD" "$p"
  fi
}

infer_repo() {
  local url
  url="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
  url="${url%/}"
  url="${url%.git}"
  if [[ "$url" =~ github\.com[:/]([^/]+/[^/]+)$ ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
  else
    printf '%s\n' "$DEFAULT_REPO"
  fi
}

# Keep in step with requires-python in pyproject.toml.
python_supported() {
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

find_python() {
  local candidate
  for candidate in "$ROOT/.venv/bin/python" python3 python; do
    if [ -x "$candidate" ] || command -v "$candidate" >/dev/null 2>&1; then
      if python_supported "$candidate"; then
        # An absolute path: uv reads a bare "python3" as a version request and may pick another interpreter.
        "$candidate" -c 'import sys; print(sys.executable)'
        return 0
      fi
    fi
  done
  die "Python >= 3.11 is required"
}

sha256_entries() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$@"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    die "neither shasum nor sha256sum is installed"
  fi
}

sha256_verify() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c "$1"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$1"
  else
    die "neither shasum nor sha256sum is installed"
  fi
}

check_source_versions() {
  local python_bin="$1"
  local expected_version="$2"

  "$python_bin" - "$ROOT" "$expected_version" <<'PY'
import ast
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
expected = sys.argv[2]


def read_pyproject_project(path: pathlib.Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        in_project = False
        name = version = None
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                in_project = line == "[project]"
                continue
            if not in_project:
                continue
            m = re.match(r'^(name|version)\s*=\s*"([^"]+)"', line)
            if m:
                if m.group(1) == "name":
                    name = m.group(2)
                elif m.group(1) == "version":
                    version = m.group(2)
        if not name or not version:
            raise SystemExit(f"ERROR: failed to parse [project] name/version from {path}")
        return name, version
    data = tomllib.loads(text)
    project = data.get("project", {})
    return str(project.get("name", "")), str(project.get("version", ""))


def read_constant(source: str, target_name: str, label: str) -> str:
    tree = ast.parse(source, filename=label)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == target_name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == target_name:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    raise SystemExit(f"ERROR: could not find string constant {target_name} in {label}")


pkg_name, pyproject_ver = read_pyproject_project(root / "pyproject.toml")
init_ver = read_constant(
    (root / "src/ggate/__init__.py").read_text(encoding="utf-8"),
    "__version__",
    "src/ggate/__init__.py",
)
event_ver = read_constant(
    (root / "src/ggate/core/event.py").read_text(encoding="utf-8"),
    "SDK_VERSION",
    "src/ggate/core/event.py",
)

errors = []
if pkg_name != "ggate":
    errors.append(f"pyproject.toml [project].name is {pkg_name!r}, expected 'ggate'")
if pyproject_ver != expected:
    errors.append(f"pyproject.toml [project].version is {pyproject_ver!r}, expected {expected!r}")
if init_ver != expected:
    errors.append(f"src/ggate/__init__.py __version__ is {init_ver!r}, expected {expected!r}")
if event_ver != expected:
    errors.append(f"src/ggate/core/event.py SDK_VERSION is {event_ver!r}, expected {expected!r}")

if errors:
    raise SystemExit("ERROR: version mismatch:\n  - " + "\n  - ".join(errors))
PY
}

run_tests() {
  local python_bin="$1"
  TEST_GGATE_HOME="$(mktemp -d "${TMPDIR:-/tmp}/ggate-python-test-home-XXXXXX")"

  log "Running pytest suite"
  if [ -n "${VIRTUAL_ENV:-}" ] && python_supported "$VIRTUAL_ENV/bin/python" && "$VIRTUAL_ENV/bin/python" -m pytest --version >/dev/null 2>&1; then
    (
      cd "$ROOT"
      unset GGATE_CONFIG GGATE_CONSOLE_URL GGATE_API_KEY
      GGATE_HOME="$TEST_GGATE_HOME" "$VIRTUAL_ENV/bin/python" -m pytest tests
    )
    return 0
  fi

  if [ -x "$ROOT/.venv/bin/python" ] && python_supported "$ROOT/.venv/bin/python" && "$ROOT/.venv/bin/python" -m pytest --version >/dev/null 2>&1; then
    (
      cd "$ROOT"
      unset GGATE_CONFIG GGATE_CONSOLE_URL GGATE_API_KEY
      GGATE_HOME="$TEST_GGATE_HOME" "$ROOT/.venv/bin/python" -m pytest tests
    )
    return 0
  fi

  if command -v uv >/dev/null 2>&1; then
    local dev_deps=()
    local dep
    while IFS= read -r dep; do
      [ -n "$dep" ] && dev_deps+=(--with "$dep")
    done < <("$python_bin" - "$ROOT/pyproject.toml" <<'PY'
import pathlib, re, sys
text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
try:
    import tomllib
    deps = tomllib.loads(text).get("project", {}).get("optional-dependencies", {}).get("dev", [])
except ModuleNotFoundError:
    m = re.search(r'^dev\s*=\s*\[([^\]]*)\]', text, re.MULTILINE)
    deps = re.findall(r'"([^"]+)"', m.group(1)) if m else ["pytest>=9.2.0,<10"]
for d in deps:
    print(d)
PY
)
    (
      cd "$ROOT"
      unset GGATE_CONFIG GGATE_CONSOLE_URL GGATE_API_KEY
      GGATE_HOME="$TEST_GGATE_HOME" uv run --no-project --python "$python_bin" "${dev_deps[@]}" --with-editable "$ROOT" python -m pytest tests
    )
    return 0
  fi

  if "$python_bin" -m pytest --version >/dev/null 2>&1; then
    (
      cd "$ROOT"
      unset GGATE_CONFIG GGATE_CONSOLE_URL GGATE_API_KEY
      GGATE_HOME="$TEST_GGATE_HOME" "$python_bin" -m pytest tests
    )
    return 0
  fi

  die "pytest not found (install dev dependencies or re-run with --skip-tests)"
}

build_packages() {
  local python_bin="$1"
  local stage_dir="$2"

  log "Building wheel and sdist into staging directory"
  if command -v uv >/dev/null 2>&1; then
    (cd "$ROOT" && uv build --out-dir "$stage_dir")
    rm -f "$stage_dir/.gitignore"
  elif "$python_bin" -m build --version >/dev/null 2>&1; then
    (cd "$ROOT" && "$python_bin" -m build --outdir "$stage_dir")
  else
    die "neither 'uv' nor 'python -m build' is available to build packages"
  fi
}

verify_built_packages() {
  local python_bin="$1"
  local stage_dir="$2"
  local expected_version="$3"
  local whl_name="$4"
  local sdist_name="$5"

  log "Verifying built archives and embedded versions"
  "$python_bin" - "$stage_dir" "$expected_version" "$whl_name" "$sdist_name" <<'PY'
import ast
from email.parser import Parser
import pathlib
import re
import sys
import tarfile
import zipfile

stage = pathlib.Path(sys.argv[1])
expected = sys.argv[2]
whl_name = sys.argv[3]
sdist_name = sys.argv[4]

actual_files = sorted(p.name for p in stage.iterdir() if p.is_file())
expected_files = sorted([whl_name, sdist_name])
if actual_files != expected_files:
    raise SystemExit(
        f"ERROR: unexpected build output in {stage}: {actual_files} != {expected_files}"
    )


def check_ast_const(source: str, name: str, label: str):
    tree = ast.parse(source, filename=label)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if isinstance(node.value, ast.Constant) and node.value.value == expected:
                        return
                    raise SystemExit(f"ERROR: {name} in {label} does not equal {expected!r}")
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                if isinstance(node.value, ast.Constant) and node.value.value == expected:
                    return
                raise SystemExit(f"ERROR: {name} in {label} does not equal {expected!r}")
    raise SystemExit(f"ERROR: {name} not found in {label}")


def check_metadata(raw: str, label: str):
    msg = Parser().parsestr(raw)
    if msg.get("Name") != "ggate":
        raise SystemExit(f"ERROR: {label} Name is {msg.get('Name')!r}, expected 'ggate'")
    if msg.get("Version") != expected:
        raise SystemExit(f"ERROR: {label} Version is {msg.get('Version')!r}, expected {expected!r}")


whl_path = stage / whl_name
with zipfile.ZipFile(whl_path) as zf:
    meta_path = f"ggate-{expected}.dist-info/METADATA"
    if meta_path not in zf.namelist():
        raise SystemExit(f"ERROR: missing {meta_path} inside {whl_name}")
    check_metadata(zf.read(meta_path).decode("utf-8"), f"{whl_name}:{meta_path}")
    check_ast_const(
        zf.read("ggate/__init__.py").decode("utf-8"),
        "__version__",
        f"{whl_name}:ggate/__init__.py",
    )
    check_ast_const(
        zf.read("ggate/core/event.py").decode("utf-8"),
        "SDK_VERSION",
        f"{whl_name}:ggate/core/event.py",
    )

sdist_path = stage / sdist_name
prefix = f"ggate-{expected}"
with tarfile.open(sdist_path, "r:gz") as tf:
    pkg_info = tf.extractfile(f"{prefix}/PKG-INFO")
    if pkg_info is None:
        raise SystemExit(f"ERROR: missing {prefix}/PKG-INFO inside {sdist_name}")
    check_metadata(pkg_info.read().decode("utf-8"), f"{sdist_name}:{prefix}/PKG-INFO")

    pyproject_f = tf.extractfile(f"{prefix}/pyproject.toml")
    if pyproject_f is None:
        raise SystemExit(f"ERROR: missing {prefix}/pyproject.toml inside {sdist_name}")
    pyproject_text = pyproject_f.read().decode("utf-8")
    if not re.search(rf'^version\s*=\s*"{re.escape(expected)}"\s*$', pyproject_text, re.MULTILINE):
        raise SystemExit(f"ERROR: {sdist_name}:{prefix}/pyproject.toml version does not equal {expected!r}")

    init_f = tf.extractfile(f"{prefix}/src/ggate/__init__.py")
    event_f = tf.extractfile(f"{prefix}/src/ggate/core/event.py")
    if init_f is None or event_f is None:
        raise SystemExit(f"ERROR: missing package source files inside {sdist_name}")
    check_ast_const(init_f.read().decode("utf-8"), "__version__", f"{sdist_name}:{prefix}/src/ggate/__init__.py")
    check_ast_const(event_f.read().decode("utf-8"), "SDK_VERSION", f"{sdist_name}:{prefix}/src/ggate/core/event.py")
PY
}

main() {
  local raw_tag=""
  local repo=""
  local out_dir=""
  local skip_tests=0
  local build_only=0
  local dry_run=0
  local create_release=0
  local draft=0
  local prerelease=0
  local target=""
  local title=""
  local notes=""
  local has_notes=0
  local notes_file=""

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --repo)
        [ "$#" -ge 2 ] || die "--repo requires a value"
        repo="$2"
        shift 2
        ;;
      --out-dir)
        [ "$#" -ge 2 ] || die "--out-dir requires a value"
        out_dir="$(resolve_caller_path "$2")"
        shift 2
        ;;
      --skip-tests)
        skip_tests=1
        shift
        ;;
      --build-only)
        build_only=1
        shift
        ;;
      --dry-run)
        dry_run=1
        shift
        ;;
      --create)
        create_release=1
        shift
        ;;
      --draft)
        draft=1
        shift
        ;;
      --prerelease)
        prerelease=1
        shift
        ;;
      --target)
        [ "$#" -ge 2 ] || die "--target requires a value"
        target="$2"
        shift 2
        ;;
      --title)
        [ "$#" -ge 2 ] || die "--title requires a value"
        title="$2"
        shift 2
        ;;
      --notes)
        [ "$#" -ge 2 ] || die "--notes requires a value"
        notes="$2"
        has_notes=1
        shift 2
        ;;
      --notes-file)
        [ "$#" -ge 2 ] || die "--notes-file requires a value"
        notes_file="$(resolve_caller_path "$2")"
        [ -f "$notes_file" ] || die "notes file not found: $notes_file"
        shift 2
        ;;
      --generate-notes)
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      -*)
        die "unknown option: $1 (see --help)"
        ;;
      *)
        [ -z "$raw_tag" ] || die "unexpected extra argument: $1"
        raw_tag="$1"
        shift
        ;;
    esac
  done

  [ -n "$raw_tag" ] || {
    usage >&2
    exit 2
  }

  local version tag
  if [[ "$raw_tag" =~ ^v?([0-9]+\.[0-9]+\.[0-9]+([.-]?[0-9A-Za-z.-]+)?)$ ]]; then
    version="${BASH_REMATCH[1]}"
    tag="v${version}"
  else
    die "invalid release tag '$raw_tag' (expected e.g. v0.8.0 or 0.8.0)"
  fi

  if [ -z "$repo" ]; then
    repo="$(infer_repo)"
  fi

  local python_bin
  python_bin="$(find_python)"

  if [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null || true)" ]; then
    warn "git working tree has uncommitted changes"
  fi

  log "Checking repository version matches $version ($tag)"
  check_source_versions "$python_bin" "$version"

  if [ "$skip_tests" -eq 0 ]; then
    run_tests "$python_bin"
  else
    log "Skipping tests (--skip-tests)"
  fi

  STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ggate-python-release-XXXXXX")"
  build_packages "$python_bin" "$STAGE_DIR"

  local whl_name="ggate-${version}-py3-none-any.whl"
  local sdist_name="ggate-${version}.tar.gz"
  verify_built_packages "$python_bin" "$STAGE_DIR" "$version" "$whl_name" "$sdist_name"

  log "Generating and verifying SHA256SUMS"
  (
    cd "$STAGE_DIR"
    LC_ALL=C sha256_entries "$whl_name" "$sdist_name" > SHA256SUMS
    sha256_verify SHA256SUMS
  )

  local assets=(
    "$STAGE_DIR/$whl_name"
    "$STAGE_DIR/$sdist_name"
    "$STAGE_DIR/SHA256SUMS"
  )

  if [ "$build_only" -eq 1 ] && [ -z "$out_dir" ]; then
    out_dir="$ROOT/dist/release-$tag"
  fi

  if [ -n "$out_dir" ]; then
    mkdir -p "$out_dir"
    cp "${assets[@]}" "$out_dir/"
    log "Copied assets to $out_dir"
  fi

  printf '\nPrepared release assets for %s (%s):\n' "$tag" "$repo"
  cat "$STAGE_DIR/SHA256SUMS"

  if [ "$build_only" -eq 1 ]; then
    log "Build-only mode complete"
    return 0
  fi

  if [ "$dry_run" -eq 1 ]; then
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
      if gh release view "$tag" --repo "$repo" >/dev/null 2>&1; then
        log "DRY RUN: release '$tag' exists in '$repo'; would run:"
        printf '  gh release upload %q %q %q %q --repo %q --clobber\n' \
          "$tag" "$whl_name" "$sdist_name" "SHA256SUMS" "$repo"
      elif [ "$create_release" -eq 1 ]; then
        log "DRY RUN: release '$tag' does not exist in '$repo'; would run:"
        printf '  gh release create %q %q %q %q --repo %q --title %q\n' \
          "$tag" "$whl_name" "$sdist_name" "SHA256SUMS" "$repo" "${title:-$tag}"
      else
        warn "DRY RUN: release '$tag' was not found in '$repo' (create it first or pass --create)"
        printf '  gh release upload %q %q %q %q --repo %q --clobber\n' \
          "$tag" "$whl_name" "$sdist_name" "SHA256SUMS" "$repo"
      fi
    else
      log "DRY RUN: gh CLI unavailable or unauthenticated; planned upload:"
      printf '  gh release upload %q %q %q %q --repo %q --clobber\n' \
        "$tag" "$whl_name" "$sdist_name" "SHA256SUMS" "$repo"
    fi
    return 0
  fi

  command -v gh >/dev/null 2>&1 || die "gh CLI is required to upload release assets"
  gh auth status >/dev/null 2>&1 || die "gh CLI is not authenticated (run 'gh auth login' or set GITHUB_TOKEN)"

  local release_check release_rc
  set +e
  release_check="$(gh release view "$tag" --repo "$repo" --json url,isDraft 2>&1)"
  release_rc=$?
  set -e

  if [ "$release_rc" -eq 0 ]; then
    log "Uploading assets to existing release $tag in $repo"
    gh release upload "$tag" "${assets[@]}" --repo "$repo" --clobber
  elif [[ "$release_check" == *"release not found"* ]]; then
    if [ "$create_release" -ne 1 ]; then
      die "release '$tag' does not exist in '$repo'. Create it on GitHub first, or re-run with --create."
    fi
    local create_args=("$tag" --repo "$repo" --title "${title:-$tag}")
    [ "$draft" -eq 1 ] && create_args+=(--draft)
    [ "$prerelease" -eq 1 ] && create_args+=(--prerelease)
    [ -n "$target" ] && create_args+=(--target "$target")
    if [ -n "$notes_file" ]; then
      create_args+=(--notes-file "$notes_file")
    elif [ "$has_notes" -eq 1 ]; then
      create_args+=(--notes "$notes")
    else
      create_args+=(--generate-notes)
    fi
    log "Creating release $tag in $repo and uploading assets"
    gh release create "${create_args[@]}" "${assets[@]}"
  else
    die "failed to query release '$tag' in '$repo': $release_check"
  fi

  log "Uploaded assets to https://github.com/$repo/releases/tag/$tag"
}

main "$@"
