from PIL import Image
from data.datasets import MVTecBottleDataset, MVTecDataset


def _image(path):
    path.parent.mkdir(parents=True,exist_ok=True); Image.new("RGB",(4,4)).save(path)


def test_dataset_and_masks(tmp_path):
    root=tmp_path/"bottle"; _image(root/"train/good/001.png"); _image(root/"test/good/002.png")
    _image(root/"test/broken/003.png"); _image(root/"ground_truth/broken/003_mask.png")
    dataset=MVTecBottleDataset(root); samples=dataset.get_test_samples()
    assert len(dataset.get_train_images())==1 and {s["label"] for s in samples}=={0,1}
    assert dataset.load_mask(next(s for s in samples if s["label"])) is not None


def test_missing_category_is_clear(tmp_path):
    try: MVTecDataset(tmp_path,"cable")
    except FileNotFoundError as error: assert "cable" in str(error)
