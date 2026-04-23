import argparse
import shutil
from pathlib import Path

from vidata.utils.multiprocess import multiprocess_iter

from semantic_segmentation.datasets.preprocessing.utils import get_file_names, reduce_class_id

# fmt: off
CLASSES = ['wall', 'building, edifice', 'sky', 'floor, flooring', 'tree', 'ceiling', 'road, route', 'bed',
           'windowpane, window', 'grass', 'cabinet', 'sidewalk, pavement',
           'person, individual, someone, somebody, mortal, soul', 'earth, ground', 'door, double door', 'table',
           'mountain, mount', 'plant, flora, plant life', 'curtain, drape, drapery, mantle, pall', 'chair',
           'car, auto, automobile, machine, motorcar', 'water', 'painting, picture', 'sofa, couch, lounge', 'shelf',
           'house', 'sea', 'mirror', 'rug, carpet, carpeting', 'field', 'armchair', 'seat', 'fence, fencing', 'desk',
           'rock, stone', 'wardrobe, closet, press', 'lamp', 'bathtub, bathing tub, bath, tub', 'railing, rail',
           'cushion', 'base, pedestal, stand', 'box', 'column, pillar', 'signboard, sign',
           'chest of drawers, chest, bureau, dresser', 'counter', 'sand', 'sink', 'skyscraper',
           'fireplace, hearth, open fireplace', 'refrigerator, icebox', 'grandstand, covered stand', 'path',
           'stairs, steps', 'runway', 'case, display case, showcase, vitrine', 'pool table, billiard table, snooker table',
           'pillow', 'screen door, screen', 'stairway, staircase', 'river', 'bridge, span', 'bookcase', 'blind, screen',
           'coffee table, cocktail table', 'toilet, can, commode, crapper, pot, potty, stool, throne', 'flower', 'book',
           'hill', 'bench', 'countertop', 'stove, kitchen stove, range, kitchen range, cooking stove', 'palm, palm tree',
           'kitchen island', 'computer, computing machine, computing device, data processor, electronic computer, information processing system',
           'swivel chair', 'boat', 'bar', 'arcade machine', 'hovel, hut, hutch, shack, shanty',
           'bus, autobus, coach, charabanc, double-decker, jitney, motorbus, motorcoach, omnibus, passenger vehicle',
           'towel', 'light, light source', 'truck, motortruck', 'tower', 'chandelier, pendant, pendent',
           'awning, sunshade, sunblind', 'streetlight, street lamp', 'booth, cubicle, stall, kiosk',
           'television receiver, television, television set, tv, tv set, idiot box, boob tube, telly, goggle box',
           'airplane, aeroplane, plane', 'dirt track', 'apparel, wearing apparel, dress, clothes', 'pole',
           'land, ground, soil', 'bannister, banister, balustrade, balusters, handrail',
           'escalator, moving staircase, moving stairway', 'ottoman, pouf, pouffe, puff, hassock', 'bottle',
           'buffet, counter, sideboard', 'poster, posting, placard, notice, bill, card', 'stage', 'van',
           'ship', 'fountain', 'conveyer belt, conveyor belt, conveyer, conveyor, transporter', 'canopy',
           'washer, automatic washer, washing machine', 'plaything, toy', 'swimming pool, swimming bath, natatorium',
           'stool', 'barrel, cask', 'basket, handbasket', 'waterfall, falls', 'tent, collapsible shelter', 'bag',
           'minibike, motorbike', 'cradle', 'oven', 'ball', 'food, solid food', 'step, stair', 'tank, storage tank',
           'trade name, brand name, brand, marque', 'microwave, microwave oven', 'pot, flowerpot',
           'animal, animate being, beast, brute, creature, fauna', 'bicycle, bike, wheel, cycle', 'lake',
           'dishwasher, dish washer, dishwashing machine', 'screen, silver screen, projection screen', 'blanket, cover',
           'sculpture', 'hood, exhaust hood', 'sconce', 'vase', 'traffic light, traffic signal, stoplight', 'tray',
           'ashcan, trash can, garbage can, wastebin, ash bin, ash-bin, ashbin, dustbin, trash barrel, trash bin',
           'fan', 'pier, wharf, wharfage, dock', 'crt screen', 'plate', 'monitor, monitoring device',
           'bulletin board, notice board', 'shower', 'radiator', 'glass, drinking glass', 'clock', 'flag']
# fmt: on


def preprocess_ade20k(input_dir, output_dir, num_processes):
    """Preprocess the cityscapes dataset by remapping the class ids into the 19 class format."""
    ds_name = "ADE20K"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / ds_name
    output_dir.mkdir(parents=True, exist_ok=True)

    len_train = 20210
    len_val = 2000

    with open(output_dir / "labels.txt", "w") as f:
        for idx, name in enumerate(CLASSES):
            f.write(f"{idx}: {name}\n")

    # --- 1. Process Images --- #
    print(f"Preprocessed {ds_name} images will be stored in: {output_dir / 'images'}")
    path_train = input_dir / "ADEChallengeData2016" / "images" / "training"
    path_val = input_dir / "ADEChallengeData2016" / "images" / "validation"
    pattern_train = None
    pattern_val = None
    ftype = ".jpg"

    train_img_in, train_img_out = get_file_names(
        path_train, ftype, pattern_train, output_dir / "images" / "train", len_train
    )
    val_img_in, val_img_out = get_file_names(
        path_val, ftype, pattern_val, output_dir / "images" / "val", len_val
    )
    files_in = train_img_in + val_img_in
    files_out = train_img_out + val_img_out

    multiprocess_iter(
        shutil.copy,
        iterables={"src": files_in, "dst": files_out},
        p=num_processes,
        desc=f"Processing {ds_name} Images",
    )

    # --- 2. Process Labels --- #
    print(f"Preprocessed {ds_name} labels will be stored in: {output_dir/'labels'}")
    path_train = input_dir / "ADEChallengeData2016" / "annotations" / "training"
    path_val = input_dir / "ADEChallengeData2016" / "annotations" / "validation"
    pattern_train = None
    pattern_val = None
    ftype = ".png"

    train_lbl_in, train_lbl_out = get_file_names(
        path_train, ftype, pattern_train, output_dir / "labels" / "train", len_train
    )
    val_lbl_in, val_lbl_out = get_file_names(
        path_val, ftype, pattern_val, output_dir / "labels" / "val", len_val
    )
    files_in = train_lbl_in + val_lbl_in
    files_out = train_lbl_out + val_lbl_out

    multiprocess_iter(
        reduce_class_id,
        iterables={"file_in": files_in, "file_out": files_out},
        p=num_processes,
        desc=f"Processing {ds_name} Labels",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir", type=str)
    parser.add_argument("-o", "--output_dir", type=str)
    parser.add_argument("--num_processes", type=int, default=16)
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    p = args.num_processes

    preprocess_ade20k(input_dir, output_dir, p)
