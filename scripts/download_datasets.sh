#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash scripts/download_datasets.sh DATASET NEW_DIRECTORY' \
        'Downloads and prepares: voc2012, coco-stuff (validation), partimagenet' \
        'Archive only: coco-train-images' \
        'Manual access: cc3m, imagenet, cityscapes' \
        'Requires curl and the installed CoSAE Python environment.' \
        'The parent directory must exist; NEW_DIRECTORY must not.'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 2 ]]; then
    usage >&2
    exit 2
fi

case "$1" in
    voc2012)
        urls=('https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar')
        ;;
    coco-stuff)
        urls=(
            'http://images.cocodataset.org/zips/val2017.zip'
            'https://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip'
        )
        ;;
    coco-train-images)
        urls=('http://images.cocodataset.org/zips/train2017.zip')
        ;;
    partimagenet)
        urls=(
            'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz'
            'https://huggingface.co/datasets/turkeyju/PartImageNet/resolve/main/PartImageNet_Seg.zip'
        )
        ;;
    cc3m)
        printf '%s\n' 'Obtain CC3M from https://huggingface.co/datasets/google-research-datasets/conceptual_captions'
        printf '%s\n' 'This provides captions and image URLs. Download and prepare the images yourself.'
        exit 2
        ;;
    imagenet)
        printf '%s\n' 'Request access and download from https://www.image-net.org/challenges/LSVRC/2012/'
        exit 2
        ;;
    cityscapes)
        printf '%s\n' 'Register and download from https://www.cityscapes-dataset.com/downloads/'
        exit 2
        ;;
    *)
        printf 'Unknown dataset: %s\n' "$1" >&2
        usage >&2
        exit 2
        ;;
esac

command -v curl >/dev/null
script_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $1 != coco-train-images ]]; then
    python "$script_directory/prepare_datasets.py" --help >/dev/null
fi
destination=$2
mkdir -- "$destination"
download_directory="$destination/downloads"
if [[ $1 == coco-train-images ]]; then
    download_directory=$destination
else
    mkdir -- "$download_directory"
fi
for url in "${urls[@]}"; do
    filename=${url##*/}
    printf 'Official download: %s\n' "$url"
    curl --fail --location --show-error --connect-timeout 30 \
        --proto '=http,https' --proto-redir '=http,https' \
        --output "$download_directory/$filename.part" "$url"
    mv -- "$download_directory/$filename.part" "$download_directory/$filename"
done
if [[ $1 == coco-train-images ]]; then
    printf 'Training-image archive saved in %s.\n' "$destination"
else
    python "$script_directory/prepare_datasets.py" "$1" "$destination"
fi
