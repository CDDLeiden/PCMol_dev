#!/usr/bin/env bash
#
# PCMol 1.1 setup: create the conda environment, install the package, and
# download the pretrained model.
#
# The model archive is checksummed before it is extracted. The expected digest
# lives in data/models/XL.tar.sha256; if that file has not been filled in yet,
# an interactive run asks before continuing and prints the digest it saw, so a
# maintainer can record it once. Non-interactive runs abort instead.
#
# Environment variables:
#   PCMOL_MODEL_URL       override the download URL
#   PCMOL_MODEL_SHA256    expected digest, overriding the digest file
#   PCMOL_SKIP_CHECKSUM=1 proceed without verification (not recommended)
#   PCMOL_SKIP_CONDA=1    skip environment creation (install into the current env)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_URL="${PCMOL_MODEL_URL:-https://surfdrive.surf.nl/files/index.php/s/T0wUBOmAEYYxxOo/download}"
MODEL_DIR="${SCRIPT_DIR}/data/models"
ARCHIVE="${MODEL_DIR}/XL.tar"
DIGEST_FILE="${MODEL_DIR}/XL.tar.sha256"

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
if [ "${PCMOL_SKIP_CONDA:-0}" = "1" ]; then
    printf '\nSkipping conda environment creation (PCMOL_SKIP_CONDA=1).\n'
    python -m pip install -e "${SCRIPT_DIR}"
else
    printf '\n\nSetting up the conda environment...\n'
    conda env create -f "${SCRIPT_DIR}/environment.yml" || \
        echo "conda env create failed (the environment may already exist); continuing." >&2
    # shellcheck disable=SC1091
    eval "$(conda shell.bash hook)"
    conda activate pcmol
fi

# ---------------------------------------------------------------------------
# Expected digest
# ---------------------------------------------------------------------------
MODEL_SHA256="${PCMOL_MODEL_SHA256:-}"
if [ -z "${MODEL_SHA256}" ] && [ -f "${DIGEST_FILE}" ]; then
    # Accept either a bare digest or `sha256sum` output ("<digest>  XL.tar").
    MODEL_SHA256="$(grep -vE '^\s*(#|$)' "${DIGEST_FILE}" | tr -s ' ' | cut -d' ' -f1 | head -n1 || true)"
fi
case "${MODEL_SHA256}" in
    *PUT_THE_DIGEST_HERE*|"") MODEL_SHA256="" ;;
esac

printf '\n\nDownloading the model files...\n'
mkdir -p "${MODEL_DIR}"

if [ -f "${MODEL_DIR}/XL/model_7.pkg" ]; then
    echo "Model already present at ${MODEL_DIR}/XL; skipping download."
else
    curl --fail --location --retry 3 --output "${ARCHIVE}" "${MODEL_URL}"
    ACTUAL="$(sha256sum "${ARCHIVE}" | cut -d' ' -f1)"

    if [ -n "${MODEL_SHA256}" ]; then
        if [ "${ACTUAL}" != "${MODEL_SHA256}" ]; then
            echo "ERROR: checksum mismatch for XL.tar. Refusing to extract." >&2
            echo "  Expected: ${MODEL_SHA256}" >&2
            echo "  Actual:   ${ACTUAL}" >&2
            rm -f "${ARCHIVE}"
            exit 1
        fi
        echo "Checksum verified."
    elif [ "${PCMOL_SKIP_CHECKSUM:-0}" = "1" ]; then
        echo "WARNING: skipping checksum verification (PCMOL_SKIP_CHECKSUM=1)." >&2
        echo "         Digest of what was downloaded: ${ACTUAL}" >&2
    else
        echo >&2
        echo "No expected checksum is recorded for the model archive." >&2
        echo "The checkpoint is loaded by torch.load, so an altered archive is a" >&2
        echo "serious matter. The digest of what was just downloaded is:" >&2
        echo >&2
        echo "    ${ACTUAL}" >&2
        echo >&2
        echo "If that matches the digest published for PCMol XL, record it with:" >&2
        echo >&2
        echo "    echo '${ACTUAL}  XL.tar' > ${DIGEST_FILE}" >&2
        echo >&2
        echo "and commit it, so nobody has to answer this prompt again." >&2
        echo >&2

        if [ -t 0 ]; then
            read -r -p "Continue without verification? [y/N] " reply
            case "${reply}" in
                [yY]|[yY][eE][sS]) echo "Continuing unverified." >&2 ;;
                *) echo "Aborted." >&2; rm -f "${ARCHIVE}"; exit 1 ;;
            esac
        else
            echo "Not an interactive terminal; aborting rather than guessing." >&2
            echo "Set PCMOL_SKIP_CHECKSUM=1 to proceed anyway." >&2
            rm -f "${ARCHIVE}"
            exit 1
        fi
    fi

    # Reject absolute paths and traversal before extracting anything.
    if tar -tf "${ARCHIVE}" | grep -Eq '(^/|^\.\./|/\.\./)'; then
        echo "ERROR: archive contains absolute or traversing paths. Refusing to extract." >&2
        rm -f "${ARCHIVE}"
        exit 1
    fi

    tar --no-same-owner --no-same-permissions -xf "${ARCHIVE}" -C "${MODEL_DIR}"
    rm -f "${ARCHIVE}"
fi

printf '\n\nTesting the installation: generating SMILES for P29275 (A2AR_HUMAN)...\n'
python -m pcmol.generate --target P29275 --device cpu --repeat 2

cat <<'EOM'

**************

Installation complete. Activate the environment with:
    conda activate pcmol

Generate molecules for a target:
    pcmol-generate --target P29275

Without a GPU, add --device cpu:
    pcmol-generate --target P29275 --device cpu

More options:
    pcmol-generate --help
**************

EOM
