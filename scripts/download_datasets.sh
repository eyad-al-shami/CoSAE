#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash scripts/download_datasets.sh DATASET NEW_DIRECTORY' \
        'Downloads: voc2012, coco-stuff, coco-train-images, partimagenet' \
        'Manual access: cc3m, imagenet, cityscapes' \
        'Requires curl. The parent directory must exist; NEW_DIRECTORY must not.' \
        'Archives are not extracted or converted. See README.md for data layouts.'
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
        urls=('https://huggingface.co/datasets/turkeyju/PartImageNet/resolve/main/PartImageNet_Seg.zip')
        ;;
    cc3m)
        printf '%s\n' 'Obtain caption/URL lists from https://github.com/google-research-datasets/conceptual-captions'
        printf '%s\n' 'Acquire images from those original URLs and package local WebDataset shards.'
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
destination=$2
mkdir -- "$destination"
for url in "${urls[@]}"; do
    filename=${url##*/}
    printf 'Official download: %s\n' "$url"
    curl --fail --location --show-error --connect-timeout 30 \
        --proto '=http,https' --proto-redir '=http,https' \
        --output "$destination/$filename.part" "$url"
    mv -- "$destination/$filename.part" "$destination/$filename"
done
printf 'Archives saved in %s. Prepare the annotation formats described in README.md.\n' "$destination"
