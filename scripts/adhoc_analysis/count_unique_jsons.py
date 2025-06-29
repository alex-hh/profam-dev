import glob
import os

compressed_json_path_pattern = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct/bio2token_tokens/*/*.tar.gz"
json_path_pattern = "/SAN/orengolab/cath_plm/ProFam/data/foldseek/foldseek_s50_struct/bio2token_tokens/*/*.json"

compressed_jsons = glob.glob(compressed_json_path_pattern)
json_paths = glob.glob(json_path_pattern)
all_jsons = [os.path.basename(cj).replace(".tar.gz", ".json") for cj in compressed_jsons + json_paths]
unique_jsons = set(all_jsons)
print("Found total number of JSON files: ", len(all_jsons))
print("Found number of unique JSON files: ", len(unique_jsons))


