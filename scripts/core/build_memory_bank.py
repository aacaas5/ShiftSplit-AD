from data.datasets import MVTecBottleDataset
from models.dino_features import DINOFeatureExtractor
from models.memory_bank import NormalMemoryBank


dataset = MVTecBottleDataset()

train_images = dataset.get_train_images()

print("Number of normal training images:", len(train_images))

extractor = DINOFeatureExtractor()

memory_bank = NormalMemoryBank(extractor)

features = memory_bank.build(train_images)

memory_bank.save("results/normal_memory.pt")