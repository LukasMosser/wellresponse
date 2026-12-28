# Specify a forward simulation

Use a `forward` job to calculate pressures at the requested times from a known rate history. See [Run models and fits from a case file](run.md) for the surrounding configuration and command. The response grid controls the lags printed in `response.csv`. Simulation evaluates the physical model directly at elapsed times since each rate change. A coarse output grid therefore leaves the simulated pressures unchanged.

## A two-well job

The following **job object** assumes receiver columns in order A, B and rate columns in order A, B. Each row of `responses` belongs to a receiver. Each entry in the row describes that receiver's response to unit production from one source.

```json
{
  "name": "two-well-line-source",
  "method": "forward",
  "grid": {"first": 0.01, "last": 10000, "nodes": 61},
  "p0": [5000, 4998],
  "responses": [
    [
      {"model": "line_source", "radius": 1},
      {"model": "line_source", "radius": 35}
    ],
    [
      {"model": "line_source", "radius": 35},
      {"model": "line_source", "radius": 1}
    ]
  ]
}
```

The diagonal uses the well radius. A distance of 35 between wells determines the interference signal. Reciprocal responses require specifying both entries. To simulate an isolated pair, replace both off-diagonal objects with JSON `null`. For an observation well with no rate column of its own, add a receiver row only. Even a single well needs two levels of nesting, for example `"responses": [[{"model": "radial_well", "storage": 3, "skin": 2}]]`.

- Supply one initial pressure `p0` for all receivers or a list in receiver order. The default is zero. Each nonzero flow starts at its recorded time. The model assumes zero prior flow and the last rate persists. Include earlier operations and zero-rate shut-ins explicitly.
- Supply signed rate levels. Positive means production, negative means injection. Each positive rate jump subtracts its unit drawdown times the jump from absolute pressure. The simulated samples are instantaneous and noiseless.
- The default models use dimensionless variables. Use one compatible set of units for all links in a job. There is no implicit oilfield conversion. Where supported, `scale` multiplies the unit response and its derivative. Choose it so that multiplying by a rate yields a pressure in the same units as `p0`.
- Use JSON numbers for physical parameters. Strings containing numbers, booleans, unknown fields, external class names and nonfinite numbers are rejected. The only allowed models are listed below. Omit optional fields to use their defaults.

## Available models

All lengths, radii, diffusivities and response scales must be positive. The defaults below match the [forward library](forward.md).

| `model` | Parameters and defaults | Physical meaning and restrictions |
|---|---|---|
| `line_source` | `radius=1`, `scale=1` | Infinite homogeneous plane. At lag t, drawdown equals `scale × E1(radius²/(4t))/2`. Use source-to-gauge distance for interference. |
| `plane_boundary` | Required `distance`. Optional `boundary="sealed"`, `radius=1`, `scale=1` | A well at perpendicular distance greater than its radius from one straight boundary. Use `"constant_pressure"` to reverse the image sign. |
| `parallel_faults` | Required `left`, `right`. Optional `radius=1`, `scale=1` | Two sealing planes at distances greater than the well radius. Very late lags in a narrow channel can exceed the image-series limit. |
| `uniform_flux_fracture` | `half_length=1`, `scale=1` | Center pressure of a uniformly flowing fracture of total length twice the specified half-length. |
| `radial_well` | `storage=0`, `skin=0`, `omega=1`, `exchange=0`, `fault_distance=null`, `method="talbot"`, `order=null` | Unit-radius well. Storage, skin and exchange are nonnegative. Use `0 < omega < 1` and positive exchange for Warren–Root dual porosity. A sealing fault at distance greater than 1 adds a line-source image. |
| `gringarten_approximation` | `cd_exp_2skin=10000`, `method="stehfest"`, `order=10` | The Imperial assignment's forward log approximation on the **tD/CD** time axis. The storage-skin group must be positive. Use `radial_well` if any positive simulation or output lag is too short for the approximation. |
| `bilinear_fracture` | `conductivity=1`, `method="talbot"`, `order=null` | Positive conductivity. Reduced finite-length fracture model with a quarter-slope to half-slope transition. It omits late pseudoradial flow. |
| `radial_fv` | `outer_radius=100`, `boundary="closed"`, `storage=0`, `skin=0`, `cells=256` | [Annular finite volumes](radial.md). Outer radius must exceed 1, storage and skin are nonnegative, and cells is an integer of at least 2. The other boundary is `"constant_pressure"`. Dense factorization uses memory proportional to cells squared and time approximately proportional to cells cubed for each link. |
| `closed_rectangle` | Required `size`, `source`, `receiver`. Optional `radius=1`, `diffusivity=1`, `scale=1`, `storage=0`, `skin=0` | Closed rectangle with a lower-left origin. Arrays give width and height or x and y. Both well circles must fit strictly inside. Distinct wells must be more than two radii apart. |

For Laplace models, the `method` inside a response object chooses the numerical inversion. Talbot accepts integer orders 8 through 36 and defaults to 22. Stehfest accepts even integers 2 through 18 and defaults to 10. Only Stehfest is available for the Gringarten approximation. The job's outer `"method": "forward"` selects simulation.

### A rectangular reservoir link

Use this response object for a gauge at (90, 50) observing a source at (20, 50) in a sealed 120 by 80 rectangle.

```json
{
  "model": "closed_rectangle",
  "size": [120, 80],
  "source": [20, 50],
  "receiver": [90, 50],
  "radius": 0.25,
  "diffusivity": 15,
  "scale": 0.8
}
```

Use the same length unit for coordinates and radius, and length squared per time for diffusivity. For a self response set `receiver` equal to `source`. Nonnegative storage and skin are available only on the direct self term. The image approximation assumes storage has subsided by the time interference becomes appreciable. Keep geometry, diffusivity and scales consistent across the matrix.

## Inspect and reuse a simulation

| File | Contents |
|---|---|
| `pressure.csv` | `time` followed by one absolute pressure column per receiver. Use as input for a separate fit. |
| `rates.csv` | `start` followed by the supplied signed rate levels in source order. |
| `response.csv` | One row per receiver, source and lag with columns `lag,receiver,source,unit_pressure,derivative,model`. Derivative means dP/dln(t). A disconnected link has zeros and a blank model. |
| `diagnostics.json` | Input response specifications, receiver and source order, expanded starting pressures, counts of samples, periods, lags and active links, and simulated pressure minima and maxima in receiver order. |

For a recovery test, give the inverse fit just the pressure and rate histories. Reserve the known unit responses for scoring. A second simulation with changed rates, especially one flowing source at a time, tests whether the recovered links predict a different experiment.
