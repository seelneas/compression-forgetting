# Dataset Status

## PlantVillage

- Source: `mohanty/PlantVillage`, color images
- Classes: 38
- Images: 54,305
- Split: official test set retained; 10% of official training set used for validation
- Train: 39,234
- Validation: 4,362
- Test: 10,709
- Split manifest: `data/plantvillage/splits.csv`
- Checks: no duplicate paths; all 38 classes represented in each split

## PlantDoc

- Source: `pratikkayal/PlantDoc-Dataset`
- Available images in local checkout: 2,572
- Test subset: 115 images across 14 PlantVillage-mapped classes
- Test manifest: `data/plantdoc/plantdoc_test_manifest.csv`
- Checks: 115 manifest rows; all images readable; no exact duplicate files
- Note: repository checkout has case-sensitive filename collisions on macOS; six repository paths were not present in the working tree. This subset uses the files available in the checkout.
- Note: mapping is conservative; only labels with an unambiguous PlantVillage disease-class match were included.