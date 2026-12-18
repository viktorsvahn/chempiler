# Chempiler

Chemical perception and analysis for reactive MD trajectories.

Chempiler rebuilds molecular topology from scratch every frame, making it correct for
ReaxFF and other reactive force-field simulations where bonds break and form.

## Quick start

```python
from chempiler import ChempilerTrajectory, plot_rdf

traj = ChempilerTrajectory("run.traj")
traj.build(cache_file="run.h5")

print(traj.summary())

r, g = traj.rdf(center={"H2O": "O"}, target="H")
lags, msd, _ = traj.msd("H2O")

events = traj.bond_events()
frames, boundary = traj.reaction_window("HO", segment=0, buffer=10)
```

## Caching

Two layers, both opt-in through a `cache_file` argument:

- **Frames** — `traj.build(cache_file="run.h5")` writes the perception step to HDF5
  ([01](tutorials/01_getting_started.md)). Everything downstream reads those frames.
- **Results** — every analysis that loops over frames takes its own `cache_file`
  (JSON, except the frame cache itself) and loads instead of recomputing on the
  second call. A cache hit does not even load the frames.

```python
traj.build(cache_file="run.h5")

r, g = traj.rdf("O", "O", cache_file="rdf_OO.json")     # computes, writes
r, g = traj.rdf("O", "O", cache_file="rdf_OO.json")     # loads
```

The call's parameters and the number of frames are stored next to the result and
checked on load, so a cache written for a different call, or for another
trajectory, raises `ValueError` instead of handing back the wrong numbers. Use one
file per distinct call, and delete a file to recompute it.

The H-bond analyses store their chosen definition — `mode`, and every cutoff it
implies — in that key as well, so a cache written under one definition cannot be
read back under another ([08](tutorials/08_hbond.md)). Caches written before `mode`
existed will not load; delete them.

| Cached call | `cache_file` |
|---|---|
| `traj.build` | HDF5 frames |
| `traj.rdf`, `traj.window_counts` | g(r), n(r), error bars; window counts |
| `traj.msd` | MSD curve (+ block errors) |
| `traj.hbonds_at`, `traj.hbond_partner` | per-frame H-bond counts; matched partner series |
| `traj.nearest_distances`, `traj.nearest_neighbor_angles` | ranked neighbour distances / angles |
| `traj.bond_events`, `traj.frames_at_distance` | event and hit lists |
| `traj.van_hove`, `adf`, `tetrahedral_order` | p(r, τ) = 4πr² G_s(r, τ), angular distribution, q series |
| `hbond_count`, `hbond_acf` | H-bond count series, C(τ) |
| `ligand_exchange`, `coordination_dynamics` | transition lists |
| `host_exchange`, `defect_identity`, `defect_track` | committed transfers; defect identity and track |
| `defect_hbonds`, `transfer_coordinate` | per-frame defect H-bond counts; delta series |
| `stitch_identity_tracks` | stitched identity tracks + stitch log |
| `spatial_density_map`, `spatial_density_3d` | SDF histograms (HDF5) |

`chempiler.load_rdf` reads an RDF cache back without a trajectory, and
`chempiler.load_result` does the same for any other JSON result cache.

## Tutorials

### Conventional analyses

| # | Topic |
|---|---|
| [01](tutorials/01_getting_started.md) | Loading trajectories and HDF5 caching |
| [02](tutorials/02_composition.md) | Composition analysis and species lifetimes |
| [03](tutorials/03_rdf.md) | Radial distribution functions, coordination numbers, and peak structures |
| [04](tutorials/04_msd.md) | Mean squared displacement and diffusion |
| [05](tutorials/05_segmentation.md) | Trajectory segmentation and segment extraction |
| [06](tutorials/06_statistics.md) | Block averaging for statistical error estimates |

### Reactive-MD specific analyses

| # | Topic |
|---|---|
| [07](tutorials/07_kinetics.md) | Reaction kinetics — event rates and lifetime distributions |
| [08](tutorials/08_hbond.md) | Hydrogen bonds — nine cited definitions, count and autocorrelation |
| [09](tutorials/09_adf.md) | Angular distribution function |
| [10](tutorials/10_tetrahedral.md) | Tetrahedral order parameter |
| [11](tutorials/11_vanhove.md) | Van Hove self-correlation function |
| [12](tutorials/12_proton_hops.md) | Proton hops — every transfer, without a defect identity |
| [13](tutorials/13_reactive_analysis.md) | Bond events, reaction windows, and peak environments |
| [14](tutorials/14_plotting.md) | Plotting — `plot_rdf` with structure insets |
| [15](tutorials/15_defect_transport.md) | Defect transport — OH⁻/H₃O⁺ identity, Grotthuss vs vehicular, diffusion |
| [16](tutorials/16_visualisation.md) | Visualising structures — `show`, `view3d`, `plot_structure`, 2D drawing, colours |

## Package layout

```
src/chempiler/
  trajectory.py   ChempilerTrajectory — main entry point
                  + _recenter, _cluster_around helpers
  frame.py        Frame data model
  perception.py   Distance-based bond detection; get_bonds
  sphere.py       Sphere-cutoff perception for coordination complexes
  cache.py        HDF5 serialisation of perceived frames
  selectors.py    Atom / molecule index selectors used by rdf()
  rdf.py          Radial distribution function; plot_rdf
  msd.py          Mean squared displacement
  segmentation.py segment_by_molecule_count, lifetime_segments
  state_engine.py ligand_exchange, coordination_dynamics
  defect.py       defect_identity/_track/_hops/_hbonds/_rdf/_msd/_van_hove/_diffusion,
                  host_exchange, hop_species_distances, commit_identity,
                  scan_persistence, select_persistence, transfer_coordinate
  kinetics.py     reaction_kinetics
  hbond.py        hbond_count, hbond_acf, hbonds_at, HBondCounts,
                  HBondCriterion/HBOND_CRITERIA — the H-bond definitions
  adf.py          adf
  tetrahedral.py  tetrahedral_order
  vanhove.py      van_hove, van_hove_heatmap (core shared with defect_van_hove)
  view.py         show, view3d, plot_structure — 3D viewers and static figures
  colours.py      ELEM_COLOR, elem_color, elem_radius, draw_atom_2d, draw_molecule_2d
  core/
    statistics.py   Block averaging
    diskcache.py    Shared cache_file plumbing for analysis results
```
