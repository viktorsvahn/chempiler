# 16 — Visualising structures

Chempiler draws structures in three ways:

| Function | Output | Use it for |
|---|---|---|
| `show` | interactive 3D (ASE x3d) | a quick look at any structure, no options |
| `view3d` | interactive 3D (py3Dmol) | finding an orientation, labelling atoms, marking contacts |
| `plot_structure` | static 2D projection (matplotlib) | figures for papers and notebooks that must render everywhere |

All three use one colour scheme and one set of atomic radii (see
[Colours and radii](#colours-and-radii)), and these match the
[`plot_rdf`](14_plotting.md) insets. A structure looks the same in a viewer, a
figure and an RDF inset.

The viewers need packages that chempiler does not install itself:

```bash
pip install matplotlib py3Dmol ipython
```

`show` and `view3d` work only inside Jupyter. `plot_structure` works anywhere
matplotlib does.

---

## Getting a structure

Every function takes an `ase.Atoms`. The usual sources:

```python
atoms = traj.frames[100].atoms          # one whole frame

envs = traj.rdf_peak_environments(      # clusters around RDF peaks
    center={"HO": "O"}, target="H", rdf=(r, g), n_per_peak=1,
)
atoms = envs[next(iter(envs))][0]       # first cluster of the first peak

from ase.io import read
atoms = read("output/rdf_peak_1.750.xyz")
```

A whole periodic frame has hundreds of atoms. The viewers are built for clusters
of a handful to a few dozen atoms, so cut out the region you care about first
(e.g. with `rdf_peak_environments`, see [13 — Reactive analysis](13_reactive_analysis.md)).

---

## `show` — quick interactive look

```python
from chempiler import show

show(atoms)                               # one structure
show("output/rdf_peak_1.750.xyz")         # a file (frame 0)
show([atoms_a, atoms_b], labels=["before", "after"])
show(envs)                                # every RDF peak, labelled "r = … Å"
```

With an `envs` dict, `index=` picks which cluster per peak to show (default 0).
`show` uses ASE's own viewer and colours. It cannot label atoms or draw extra
bonds; use `view3d` for that.

---

## `view3d` — interactive, annotated 3D

```python
from chempiler import view3d

view3d(atoms)                             # last expression in the cell renders it
```

Drag to rotate, scroll to zoom. Atoms use chempiler's colours.

**Spheres or ball-and-stick.** By default only atom spheres are drawn (covalent
radii × `sphere_scale=0.3`). Choose one of:

```python
view3d(atoms, bonds=True)                         # ball-and-stick
view3d(atoms, radius="vdw", sphere_scale=1.0)     # space-filling, no bonds
```

Covalent radii without bonds leave bonded atoms visibly apart. Use `radius="vdw"`
when `bonds=False`. With `bonds=True`, ordinary bonds come from 3Dmol.js's own
distance heuristic, not from chempiler's bond perception.

**Labels and marked contacts.** `mark_atoms` labels atoms, and `mark_bonds`
draws a dashed line between any two atoms. Use it for a hydrogen bond, a
proton-transfer pair, or any contact that is not a covalent bond:

```python
view3d(atoms,
       mark_atoms={0: "O*", 3: "O1", 5: "H1"},   # {index: label}
       mark_bonds=[("O*", "H1"), ("H1", "O1")])  # endpoints by label or index
```

A list instead of a dict labels each atom with its index:

```python
oxygens = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "O"]
view3d(atoms, mark_atoms=oxygens)
```

**Starting orientation.** `elev`, `azim` and `roll` (degrees) set the view you
start from. You can still rotate from there. All three are needed to reproduce
an arbitrary view: free rotation has three degrees of freedom, so `elev` and
`azim` alone are not enough.

`width` and `height` set the viewer size in pixels.

`show_orientation=True` overlays the current `elev`/`azim`/`roll` while you
drag, so you can copy them into `plot_structure`. This is **experimental**.
It is only meaningful when you start from `elev=azim=roll=0`, and it has not
been verified in every browser. If the static figure does not match, adjust the
angles by eye.

Interactive output is JavaScript. GitHub's notebook preview strips it, so a
notebook shared that way shows nothing. Use `plot_structure` for anything that
has to survive that.

---

## `plot_structure` — static figure

```python
from chempiler import plot_structure

fig, ax = plot_structure(atoms, elev=20, azim=35, roll=0)
fig.savefig("cluster.png", dpi=300, bbox_inches="tight")
```

The structure is rotated by the same `elev`/`azim`/`roll` as in `view3d`, so the
same three numbers give the same view in both. It is then projected flat onto
the screen. Atoms are drawn as shaded circles, in the style of the `plot_rdf`
insets, and stacked back to front by depth. This is enough for compact clusters
but is not true 3D occlusion.

It takes the same `mark_atoms`, `mark_bonds`, `bonds`, `radius` and
`sphere_scale` as `view3d`. Here `sphere_scale` defaults to 1.0, and
`bonds=True` uses chempiler's own bond perception (`bond_scale` is passed to
it).

**Styling bonds:**

| Parameter | Default | Meaning |
|---|---|---|
| `bond_color`, `bond_width` | `'#555555'`, 1.5 | ordinary bonds |
| `mark_bond_color`, `mark_bond_width` | `'#444444'`, 1.5 | `mark_bonds` lines |
| `mark_bond_style` | `(0, (4, 3))` | matplotlib line style; `'-'` for solid |
| `mark_bond_dash` | `None` | `(dash, gap)` in Å, see below |

`mark_bond_style` dashes are measured in points, so they change size when you
zoom or resize. With `mark_bond_dash=(0.25, 0.15)` the line instead runs from
one sphere's edge to the other as a whole number of equal dashes, measured in
Å. It then keeps its size relative to the atoms and matches across panels drawn
at one scale.

**Focusing on part of the structure.** `focus_atoms` keeps some atoms opaque and
fades the rest to `fade_alpha` (default 0.25). Faded atoms still show context
without competing with the part you are discussing:

```python
plot_structure(atoms, bonds=True,
               mark_atoms={0: "O*", 5: "H1", 3: "O1"},
               mark_bonds=[("O*", "H1")],
               focus_atoms=["O*", "H1", "O1"],
               mark_bond_dash=(0.25, 0.15))
```

**Panels.** Pass `ax=` to draw into an existing axes. `fig` is then `None`:

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (rp, clusters) in zip(axes, envs.items()):
    plot_structure(clusters[0], ax=ax, bonds=True)
    ax.set_title(f"r = {rp:.2f} Å")
```

Axis ticks and frame are removed and the aspect ratio is fixed at 1, so Å are
equal in x and y.

---

## Colours and radii

```python
from chempiler import ELEM_COLOR, elem_color, elem_radius

elem_color("O")                  # '#EE6677'
elem_radius("O")                 # covalent radius, Å (also used for bond detection)
elem_radius("O", kind="vdw")     # van der Waals radius, Å
```

The colours keep the usual Jmol hues (O red, N blue, …) but use Paul Tol's
colour-blind-safe values. H is grey rather than white so it shows on a white
background. Elements not in `ELEM_COLOR` fall back to grey. For a van der Waals
radius that ASE does not have, 1.5 × the covalent radius is used.

To change a colour everywhere, including in viewers, figures and RDF insets,
edit the dict before drawing:

```python
ELEM_COLOR["O"] = "#CC3311"
```

---

## 2D drawing helpers

`plot_structure` and the `plot_rdf` insets are built on two functions, which
you can use to put atoms on any matplotlib axes, e.g. a schematic or an
annotation on a data plot:

```python
from chempiler import draw_atom_2d, draw_molecule_2d

fig, ax = plt.subplots()
draw_atom_2d(ax, 0.0, 0.0, "O")                          # one atom at (x, y) in Å
draw_molecule_2d(ax, [[2.0, 0.0], [2.8, 0.6], [2.8, -0.6]],
                 ["O", "H", "H"])                        # already-2D positions
ax.set_xlim(-1, 4); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
```

Both take `scale` (radius multiplier), `radius` (`"covalent"` or `"vdw"`) and
`zorder_base`. `draw_atom_2d` also takes `alpha`, and `highlight_dir` moves the
white highlight (default upper left) if it would be clipped at an axes edge.

Atoms are added as patches, which matplotlib does not include when it fits the
axis limits. Set `xlim`/`ylim` yourself, as above, or the atoms may be cut off.
`plot_structure` does this for you.

---

## Next steps

- [14 — Plotting](14_plotting.md): `plot_rdf` with structure insets in the same style
- [13 — Reactive analysis](13_reactive_analysis.md): extracting clusters at RDF peaks
- [15 — Defect transport](15_defect_transport.md): finding the defect atom (O*) to mark
