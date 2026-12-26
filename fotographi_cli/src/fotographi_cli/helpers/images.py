from pathlib import Path, PosixPath
import filecmp

import numpy as np

def find_images(path: str = "", indiv: bool = False) -> list[PosixPath]:
    dir = Path.cwd()
    img_path = dir / path.lstrip("/")
    all_images = [f for f in img_path.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]

    prev_index = next(dir.glob("index.npz"), None)

    if prev_index and not indiv: # check for file changes or +/- inside folder
        res = []

        with np.load("index.npz") as data: # PROBLEM: what if the all_images and prev_index aren't in order? -> use sets
            images = data["images"] # nparray of strings of posixpaths, Path() to convert back
            len_all = len(all_images)
            len_prev = len(images)

            modified_res = list(set(all_images) - set([Path(img) for img in images]))
            if len_all > len_prev: res += modified_res
            elif len_all < len_prev: res += [img for img in all_images if img not in modified_res]

            # same/modified
            new_all = [img for img in all_images if img not in modified_res]
            new_prev = [img for img in images if img not in modified_res]
            for i in range(len(new_all or new_prev)):
                new = new_all[i]
                diff = not filecmp.cmp(Path(new), Path(new_prev[i]), shallow=False) # not file.cmp() = file difference

                if diff: res.append(new)
        return res
    return all_images