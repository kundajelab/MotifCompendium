# MotifCompendium: A GPU-accelerated motif analysis package

![MotifCompendium](motifcompendium.png)

__MotifCompendium__ is a __GPU-accelerated__ package that provides a framework for comparing, clustering, annotating, filtering, and analyzing sequence motifs efficiently, at large scales.

We describe MotifCompendium, along with ENCODE GRAMMAR (Genomic Regulatory Atlas of sequence Models, Motifs, Annotations and Rules), and ENCODE MotifCompendium (a unified collection of predictive sequence motifs from ENCODE GRAMMAR), in our Technical Report: 
["A unified lexicon of predictive DNA sequence motifs from ENCODE transcription factor binding and chromatin accessibility assays"](https://doi.org/10.5281/zenodo.17123347).

> [!NOTE]
> **Version V1.1 (`v1point1` branch).** This branch is MotifCompendium V1.1 (version 1.1.0), with the package in `src/MotifCompendium/`. The `main` branch has the V1.0 releases.

## Contents

- [Installation](#installation)
- [Getting started](#getting-started)
- [Documentation/Usage](#documentationusage)
- [Tests](#tests)
- [Loading old versions of MotifCompendium](#working-with-old-versions-of-motifcompendium)
- [Problems with MotifCompendium](#problems)
- [Developers](#developers)
- [License](#license)

## Installation

These are instructions for creating a conda environment within which you can run MotifCompendium code. The following instructions assume you have conda installed in a Linux environment.

If you are creating an environment for the first time, follow:

1. Clone this GitHub repository at the `v1point1` branch: 
```
git clone -b v1point1 https://github.com/kundajelab/MotifCompendium.git
```
2. Move into the MotifCompendium directory: 
```
cd MotifCompendium
```
3. Create a conda environment:
    - If you have GPU access and want to run MotifCompendium with a GPU:
    ```
    conda env create -f environment_gpu.yml
    ```
    - If you do not have GPU access or you want to run MotifCompendium only with a CPU:
    ```
    conda env create -f environment.yml
    ```
4. Activate the environment:
```
conda activate motifcompendium-gpu # or conda activate motifcompendium, depending on which environment you built
``` 
5. Stay in the MotifCompendium directory and install package:
```
pip install -e .
```

6. If you would like to update an existing conda environment:
```
conda env update -f environment_gpu.yml --prune  # or conda env update -f environment.yml --prune, depending on which environment you want to update
```

## Getting started

Please go through the [tutorials](tutorials/README.md) to learn how to get started. Tutorial 1 can provide you with starter code but **it is highly recommended to at least go through tutorials 2-5, as well**.

## Working with old versions of MotifCompendium

**[7/25/2025]** **Old MotifCompendium objects may not be compatible with the current version of the package!** If possible, rerun your MotifCompendium code with the current version of the package. If that is not possible, you may need to upgrade your MotifCompendium object in order for it to be compatible with the newest version of the package. `MotifCompendium.load()` reads files saved by earlier versions: it hands them to `load_old()` and warns; save the object again to update the file. If the load fails, try loading with `safe=False` and saving the object; the saved version will be compatible with the package. If that also fails, try loading your object with the `load_old_compendium()` function. And if all of that still fails, please reach out on Slack for assistance.

## Documentation/Usage

The documentation (API reference and tutorials) is built with Sphinx from [`docs/`](docs/):
```
conda env create -f environment_docs.yml
conda activate motifcompendium-docs
make -C docs html  # then open docs/build/html/index.html
```
A Read The Docs will be released when the package is publicly released. Until then, please use the built documentation or the [tutorials](tutorials/README.md). Or, please feel free to look through the source code directly.

## Tests

The test suite is in [`tests/`](tests/) and runs with pytest, in the environment you installed MotifCompendium into:
```
pip install pytest
pytest tests
```

## Problems

If you run into an issue with MotifCompendium, please file a GitHub issue. And concurrently, please post a message to the #motif-compendium channel on Slack.

## Developers

Developed by Salil Deshpande & Chang M. Yun.

## License

MotifCompendium is licensed under the [MIT license](LICENSE).
