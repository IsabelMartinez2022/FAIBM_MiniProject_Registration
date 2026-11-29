#!/usr/bin/env bash
# Downloads the preprocessed data and the standard TransMorph weights (links from the
# official IXI/TransMorph_on_IXI.md and OASIS/TransMorph_on_OASIS.md).
# Run from the project root:  bash scripts/download.sh
# Needs: pip install gdown. If Google Drive refuses ("too many users"), open the
# printed link in a browser and put the file in the same place by hand.
set -e
mkdir -p data weights/IXI/TransMorph_ncc_1_diffusion_1 weights/OASIS/TransMorph_ncc_1_dsc_1_diffusion_1

# IXI: preprocessed data (1.44 GB) and TransMorph weights (0.8 GB)
gdown 1-VQewCVNj5eTtc3eQGhTM2yXBQmgm8Ol -O data/IXI_data.zip
gdown 1YjrUMjzhbZJ4UpjN5GP1y6kW_fSK6OV_ -O weights/IXI/TransMorph_ncc_1_diffusion_1/
# OASIS: preprocessed Learn2Reg Task 3 data (1.3 GB) and standard TransMorph weights (0.8 GB)
gdown 1BdEaylMDpeXtyuX5QH8l_Ut4OgenKss4 -O data/OASIS.zip
gdown 1FRDmfDreHBsvuYdCeUwauU80CWGsiUb7 -O weights/OASIS/TransMorph_ncc_1_dsc_1_diffusion_1/

cd data && for z in *.zip; do unzip -q -o "$z"; done && cd ..
echo; echo "Done. Folder contents (use these paths for --data_dir / --pkl_dir):"
find data -maxdepth 3 -type d
ls weights/*/*
