import os
import random
from shutil import move, copy
from dotenv import find_dotenv, load_dotenv

def mk_split_dir(base_path, split_name) -> None:
    new_dir_path = os.path.join(base_path, split_name)
    os.mkdir(new_dir_path)
    print(f"Created: {os.path.join(base_path, split_name)}")

def create_split_data(data_path_from: str, data_path_to: str, data_split: dict) -> None:


    # ToDo: Directory structure must be test -> nCT/NiCT/pCT not other way around


    # Check if data_dest_path exists and if not make
    class_from_dirs = os.listdir(data_path_from)

    if not os.path.exists(data_path_to):
        os.mkdir(data_path_to)
        print(f"Created directory: {data_path_to}")
        for split in list(data_split.keys()):
            # Create Train/Test/Val
            split_path = os.path.join(data_path_to, split)
            os.mkdir(split_path)
            print(f"Created: {split_path}")
            # Create classes directories
            for class_name in class_from_dirs:
                class_split_path = os.path.join(split_path, class_name)
                os.mkdir(class_split_path)
                print(f"Created: {class_split_path}")

        # Move data to class dir
        for class_from_idx in range(len(class_from_dirs)):
            if class_from_dirs[class_from_idx][0] != ".":
                # Get number of images in this class
                class_path = os.path.join(data_path_from, class_from_dirs[class_from_idx])
                img_names = os.listdir(class_path)
                img_count = len(img_names)

                # Collect random indices
                data_idxs = []   # Train, Test, Val
                for split in list(data_split.values()):
                    data_idxs.append(random.sample(range(img_count), int(img_count*split)))

                # Move images to data split directory
                for i, idxs in enumerate(data_idxs):
                    for idx in idxs:
                        path_from = os.path.join(class_path, img_names[idx])
                        path_to = os.path.join(data_path_to, list(data_split.keys())[i], class_from_dirs[class_from_idx])
                        copy(path_from, path_to)
                        print(f"{path_from} copied to {path_to}")

    else:
        print("Data split already exists.\n")

if __name__ == "__main__":
    env_path = find_dotenv()
    load_dotenv()
    DATA_PATH_ORG = os.getenv("DATA_PATH_ORG")
    DATA_PATH_SPLIT = os.getenv("DATA_PATH_SPLIT")
    create_split_data(data_path_from=DATA_PATH_ORG, data_path_to=DATA_PATH_SPLIT, data_split={"train": .7, "test": .2, "val": .1})
