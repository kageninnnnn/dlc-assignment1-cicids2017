# Data

The data is not committed: the CSVs are 1.4 GB. To reproduce, download the official CIC-IDS2017 **GeneratedLabelledFlows.zip** (TrafficLabelling CSVs) and unzip it here:

```bash
mkdir -p data/raw && cd data/raw   # run from the repository root; git does not store the empty folder
curl -L -o GeneratedLabelledFlows.zip \
  https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip
sha256sum GeneratedLabelledFlows.zip   # 7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a
unzip GeneratedLabelledFlows.zip       # -> data/raw/TrafficLabelling /*.csv (note the trailing space)
```

Original source: Canadian Institute for Cybersecurity, University of New Brunswick, https://www.unb.ca/cic/datasets/ids-2017.html.
`data/interim/` holds parquet caches that the notebook creates on its first run.
