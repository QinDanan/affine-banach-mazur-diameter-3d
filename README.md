# The Affine Banach–Mazur Diameter of Three-Dimensional Convex Bodies Strictly Exceeds 3

A smooth perturbation of the Euclidean ball gives a three-dimensional convex body whose affine Banach–Mazur distance from a tetrahedron is strictly greater than 3.

**Manuscript** [Read the paper (PDF)](paper/paper.pdf)  
**Status** Public preprint · **Version** v2 · 2026-12-08

## Problem and prior work

[Lassak and Szarek, Problem 8(i)](https://arxiv.org/abs/2611.21947), ask about the affine Banach–Mazur diameter of convex bodies. [Song and Zhang](https://arxiv.org/abs/2611.39399) give a general linear upper bound.

## Main result

For the body $L_\varepsilon$ with support function $h_\varepsilon(u)=1+\varepsilon P_5(u_3)$ on the unit sphere, the manuscript derives
$d_{\mathrm{BM}}(T_3,L_\varepsilon)=3+(49/192)\varepsilon^2+O(|\varepsilon|^3)$, where $T_3$ is a tetrahedron.

**Scope** The result settles the strict lower bound in dimension 3. It does not determine the exact diameter or settle higher dimensions.

## Reproduce

From the repository root, install the pinned SymPy dependency and run the standalone symbolic verifier. The archived [JSON certificate](artifacts/bm_diameter_3d_certificate.json) records the checks.

```bash
python3 -m pip install -r code/requirements.txt
python3 -W error code/verify_bm_diameter_3d.py --out bm_diameter_3d_certificate_repro.json
```

The verifier checks strict convexity, the spherical Hessian, the Schur-complement identity, the global minimum of the second-order coefficient, and the invariant-harmonic dimensions. Compare the regenerated JSON with the archived certificate after ignoring the environment field.

## Records and versions

- [Zenodo preprint v2, DOI: 10.5281/zenodo.24968253](https://doi.org/10.5281/zenodo.24968253) · Preferred paper record. The repository PDF matches the deposited file.

## Citation

See [CITATION.cff](CITATION.cff) for citation metadata.

## License

See [LICENSES.md](LICENSES.md) for the manuscript, verification code, and certificate licenses.
