# Release process

The next public tag is `v0.2.0`. Tags `v0.1.0` and `v0.1.1` retain the earlier spline-based versions.

Before creating it:

1. confirm Guangzheng Weng as the copyright holder in `LICENSE`;
2. confirm the author metadata in `CITATION.cff` and `.zenodo.json`;
3. verify the public repository URL in package metadata and `CITATION.cff`;
4. run all public tests in Python 3.11–3.13;
5. build and install the wheel in a clean environment;
6. build the reference container;
7. create a GitHub release from the exact `v0.2.0` tag;
8. archive that release with Zenodo;
9. add the resulting DOI to `CITATION.cff` and the manuscript.

No DOI is pre-populated because none has been assigned.
