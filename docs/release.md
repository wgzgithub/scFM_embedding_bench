# Release process

The current public release is `v0.1.1`. Existing tags are immutable and must
never be moved or reused.

Before creating a release:

1. confirm Guangzheng Weng as the copyright holder in `LICENSE`;
2. confirm the author metadata in `CITATION.cff` and `.zenodo.json`;
3. verify the public repository URL in package metadata and `CITATION.cff`;
4. run all public tests in Python 3.11–3.13;
5. build and install the wheel in a clean environment;
6. build the reference container;
7. create a GitHub release from the exact version tag;
8. archive that release with Zenodo;
9. add the resulting DOI to `CITATION.cff` and the manuscript.

The repository URL is recorded in package metadata. The Zenodo DOI remains
unset until the tagged release is archived.
