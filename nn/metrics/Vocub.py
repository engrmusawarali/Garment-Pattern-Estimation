import os
import json
from pathlib import Path
from tqdm import tqdm

# --- 1. PATTERN RULES (The "Maria Style" Dictionary) ---
# This maps [Garment_Type, Panel_Name] -> Master_Class
# This is your "Ground Truth" for the Transformer's classification head.
PATTERN_RULES = {
    "top_front": [
        ["wb_dress_sleeveless", "left_ftorso"], ["wb_dress_sleeveless", "right_ftorso"],
        ["tee", "front"], ["tee_sleeveless", "front"], ["tee_hood", "front"],
        ["dress", "top_front"], ["dress_sleeveless", "top_front"], ["jumpsuit", "up_front"],
        ["jumpsuit_sleeveless", "up_front"], ["wb_dress_sleeveless", "top_front"],
        ["wb_jumpsuit_sleeveless", "top_front"], ["jacket_sleeveless", "front_right"],
        ["jacket_hood_sleeveless", "front_right"], ["jacket_hood", "front_right"], ["jacket", "front_right"]
    ],
    "top_front_left": [
        ["jacket_sleeveless", "front_left"], ["jacket_hood_sleeveless", "front_left"],
        ["jacket_hood", "front_left"], ["jacket", "front_left"]
    ],
    "top_back": [
        ["wb_dress_sleeveless", "right_btorso"], ["wb_dress_sleeveless", "left_btorso"],
        ["tee", "back"], ["tee_sleeveless", "back"], ["tee_hood", "back"],
        ["jacket_sleeveless", "back"], ["jacket_hood_sleeveless", "back"],
        ["jacket_hood", "back"], ["jacket", "back"], ["dress", "top_back"],
        ["dress_sleeveless", "top_back"], ["jumpsuit", "up_back"],
        ["jumpsuit_sleeveless", "up_back"], ["wb_dress_sleeveless", "top_back"],
        ["wb_jumpsuit_sleeveless", "top_back"]
    ],
    "sleeve_lf": [
        ["wb_dress_sleeveless", "left_sleeve_f"], ["tee", "lfsleeve"],
        ["tee_hood", "lfsleeve"], ["jacket_hood", "lfsleeve"], ["jacket", "lfsleeve"],
        ["dress", "lfsleeve"], ["jumpsuit", "lfsleeve"]
    ],
    "sleeve_lb": [
        ["wb_dress_sleeveless", "left_sleeve_b"], ["tee", "lbsleeve"],
        ["tee_hood", "lbsleeve"], ["jacket_hood", "lbsleeve"], ["jacket", "lbsleeve"],
        ["dress", "lbsleeve"], ["jumpsuit", "lbsleeve"]
    ],
    "sleeve_rf": [
        ["wb_dress_sleeveless", "right_sleeve_f"], ["tee", "rfsleeve"],
        ["tee_hood", "rfsleeve"], ["jacket_hood", "rfsleeve"], ["dress", "rfsleeve"],
        ["jacket", "rfsleeve"], ["jumpsuit", "rfsleeve"]
    ],
    "sleeve_rb": [
        ["wb_dress_sleeveless", "right_sleeve_b"], ["tee", "rbsleeve"],
        ["tee_hood", "rbsleeve"], ["jacket_hood", "rbsleeve"], ["jacket", "rbsleeve"],
        ["dress", "rbsleeve"], ["jumpsuit", "rbsleeve"]
    ],
    "hood_left": [
        ["tee_hood", "Lhood"], ["jacket_hood_sleeveless", "Lhood"], ["jacket_hood", "Lhood"]
    ],
    "hood_right": [
        ["tee_hood", "Rhood"], ["jacket_hood_sleeveless", "Rhood"], ["jacket_hood", "Rhood"]
    ],
    "wb_front": [
        ["wb_dress_sleeveless", "wb_front"], ["wb_jumpsuit_sleeveless", "wb_front"],
        ["wb_pants_straight", "wb_front"], ["skirt_waistband", "wb_front"]
    ],
    "wb_back": [
        ["wb_dress_sleeveless", "wb_back"], ["wb_jumpsuit_sleeveless", "wb_back"],
        ["wb_pants_straight", "wb_back"], ["skirt_waistband", "wb_back"]
    ],
    "collar": [
        ["wb_dress_sleeveless", "left_collar_back"], ["wb_dress_sleeveless", "right_collar_back"],
        ["wb_dress_sleeveless", "left_collar_front"], ["wb_dress_sleeveless", "right_collar_front"]
    ]
}


# --- 2. REVERSE LOOKUP HELPER ---
def resolve_class(garment_type, panel_name):
    for master_class, pairs in PATTERN_RULES.items():
        if [garment_type, panel_name] in pairs:
            return master_class
    return "unclassified"


# --- 3. THE SCANNER ---
def build_transformer_metadata(root_path):
    base = Path(root_path)
    samples_data = []

    # Define Vocabulary
    master_classes = sorted(list(PATTERN_RULES.keys())) + ["unclassified"]
    class_to_id = {name: i for i, name in enumerate(master_classes)}

    print(f"Scanning for patterns in: {base}")
    # Finds all rand_..._specification.json files
    spec_files = list(base.rglob("*_specification.json"))

    for spec_path in tqdm(spec_files, desc="Categorizing"):
        try:
            with open(spec_path, 'r') as f:
                data = json.load(f)

            # Extract Garment Design Type
            garment_type = data.get('design', 'unknown')

            if 'pattern' in data and 'panels' in data['pattern']:
                panels = data['pattern']['panels']
                resolved_list = []

                for p_name in panels.keys():
                    m_class = resolve_class(garment_type, p_name)
                    resolved_list.append({
                        "raw_name": p_name,
                        "class": m_class,
                        "class_id": class_to_id[m_class]
                    })

                samples_data.append({
                    "file": str(spec_path),
                    "design": garment_type,
                    "panels": resolved_list
                })
        except Exception:
            continue

    # Final Config
    config = {
        "class_to_id": class_to_id,
        "id_to_class": {v: k for k, v in class_to_id.items()},
        "num_classes": len(class_to_id),
        "samples": samples_data
    }

    with open('transformer_metadata.json', 'w') as f:
        json.dump(config, f, indent=4)

    return config


# --- 4. CALLING FUNCTION ---
if __name__ == "__main__":
    TARGET = "/home/musawar/Garment-Pattern-Estimation/data/garments_5000_0/garments_5000_0/default_body/data/"
    metadata = build_transformer_metadata(TARGET)

    if metadata:
        print(f"\n✓ Metadata generated for {len(metadata['samples'])} samples.")
        print(f"✓ Transformer Vocabulary: {metadata['num_classes']} classes.")