package collectives

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// DemandMatrix is a rows x cols non-negative traffic demand table. For MoE
// All-to-All planning, entry (i, j) is the payload (in bytes or token units)
// rank i sends to rank j.
type DemandMatrix struct {
	Rows        int         `json:"rows"`
	Cols        int         `json:"cols"`
	Values      [][]float64 `json:"values"`
	Kind        string      `json:"kind,omitempty"`
	TotalTokens float64     `json:"total_tokens,omitempty"`
	Exponent    float64     `json:"exponent,omitempty"`
	Alpha       float64     `json:"alpha,omitempty"`
	Seed        int64       `json:"seed,omitempty"`
}

// NewDemandMatrix allocates a zero demand matrix.
func NewDemandMatrix(rows, cols int) (*DemandMatrix, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("demand matrix dimensions must be positive, got %dx%d", rows, cols)
	}
	values := make([][]float64, rows)
	for i := range values {
		values[i] = make([]float64, cols)
	}
	return &DemandMatrix{Rows: rows, Cols: cols, Values: values, Kind: "zero"}, nil
}

// At returns the demand at (row, col), or 0 out of bounds.
func (d *DemandMatrix) At(row, col int) float64 {
	if d == nil || row < 0 || row >= len(d.Values) || col < 0 || col >= len(d.Values[row]) {
		return 0
	}
	return d.Values[row][col]
}

// Validate checks shape and non-negative finite entries.
func (d *DemandMatrix) Validate() error {
	if d == nil {
		return fmt.Errorf("nil demand matrix")
	}
	if d.Rows <= 0 || d.Cols <= 0 || len(d.Values) != d.Rows {
		return fmt.Errorf("invalid demand matrix shape %dx%d with %d rows", d.Rows, d.Cols, len(d.Values))
	}
	for i, row := range d.Values {
		if len(row) != d.Cols {
			return fmt.Errorf("demand row %d has %d columns, want %d", i, len(row), d.Cols)
		}
		for j, v := range row {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("demand[%d][%d] is not finite", i, j)
			}
			if v < 0 {
				return fmt.Errorf("demand[%d][%d] is negative: %v", i, j, v)
			}
		}
	}
	return nil
}

// Clone returns a deep copy of the matrix.
func (d *DemandMatrix) Clone() *DemandMatrix {
	if d == nil {
		return nil
	}
	out := *d
	out.Values = make([][]float64, len(d.Values))
	for i, row := range d.Values {
		out.Values[i] = append([]float64(nil), row...)
	}
	return &out
}

// Total returns the sum of all entries.
func (d *DemandMatrix) Total() float64 {
	total := 0.0
	for _, row := range d.Values {
		for _, v := range row {
			total += v
		}
	}
	return total
}

// RowSums returns the total demand originating at each row.
func (d *DemandMatrix) RowSums() []float64 {
	if d == nil {
		return nil
	}
	out := make([]float64, len(d.Values))
	for i, row := range d.Values {
		for _, v := range row {
			out[i] += v
		}
	}
	return out
}

// ColSums returns the total demand targeting each column.
func (d *DemandMatrix) ColSums() []float64 {
	if d == nil {
		return nil
	}
	out := make([]float64, d.Cols)
	for _, row := range d.Values {
		for j, v := range row {
			if j < len(out) {
				out[j] += v
			}
		}
	}
	return out
}

// MaxEntry returns the largest single demand value and its coordinates.
func (d *DemandMatrix) MaxEntry() (row, col int, value float64) {
	row, col = -1, -1
	for i, r := range d.Values {
		for j, v := range r {
			if v > value {
				value = v
				row, col = i, j
			}
		}
	}
	return row, col, value
}

// ColumnSkew returns max(column sum) / mean(column sum), or 0 for an empty
// matrix. A value of 1 means perfectly balanced destination load.
func (d *DemandMatrix) ColumnSkew() float64 {
	cols := d.ColSums()
	if len(cols) == 0 {
		return 0
	}
	maxC, sum := 0.0, 0.0
	for _, c := range cols {
		if c > maxC {
			maxC = c
		}
		sum += c
	}
	mean := sum / float64(len(cols))
	if mean <= 0 {
		return 0
	}
	return maxC / mean
}

// HotDestinations returns column indices sorted by descending column demand.
func (d *DemandMatrix) HotDestinations() []int {
	cols := d.ColSums()
	idx := make([]int, len(cols))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool {
		if cols[idx[a]] != cols[idx[b]] {
			return cols[idx[a]] > cols[idx[b]]
		}
		return idx[a] < idx[b]
	})
	return idx
}

// ScaleInPlace multiplies every entry by factor.
func (d *DemandMatrix) ScaleInPlace(factor float64) {
	if d == nil {
		return
	}
	for i := range d.Values {
		for j := range d.Values[i] {
			d.Values[i][j] *= factor
		}
	}
	d.TotalTokens *= factor
}

// ZipfDemandMatrix builds a destination-skewed MoE demand matrix. Every source
// rank sends an equal total token budget across ranks, but destination j
// attracts weight proportional to 1/(j+1)^exponent. Hot experts (low indices)
// therefore receive a disproportionate share from all sources.
func ZipfDemandMatrix(ranks int, totalTokens, exponent float64) (*DemandMatrix, error) {
	if ranks <= 0 {
		return nil, fmt.Errorf("zipf demand matrix requires positive ranks, got %d", ranks)
	}
	if !finitePositive(totalTokens) {
		return nil, fmt.Errorf("zipf total tokens must be positive and finite, got %v", totalTokens)
	}
	if math.IsNaN(exponent) || math.IsInf(exponent, 0) || exponent < 0 {
		return nil, fmt.Errorf("zipf exponent must be finite and non-negative, got %v", exponent)
	}
	d, err := NewDemandMatrix(ranks, ranks)
	if err != nil {
		return nil, err
	}
	weights := make([]float64, ranks)
	sum := 0.0
	for j := 0; j < ranks; j++ {
		w := 1.0 / math.Pow(float64(j+1), exponent)
		weights[j] = w
		sum += w
	}
	rowBudget := totalTokens / float64(ranks)
	for i := 0; i < ranks; i++ {
		for j := 0; j < ranks; j++ {
			d.Values[i][j] = rowBudget * weights[j] / sum
		}
	}
	d.Kind = "zipf"
	d.TotalTokens = totalTokens
	d.Exponent = exponent
	return d, nil
}

// DirichletDemandMatrix generates source-by-source row distributions drawn
// from a symmetric Dirichlet(alpha) distribution using a seeded RNG. Small
// alpha produces sparse, highly skewed MoE routing; alpha=1 is uniform on the
// simplex; larger alpha approaches balanced rows.
func DirichletDemandMatrix(ranks int, totalTokens, alpha float64, seed int64) (*DemandMatrix, error) {
	if ranks <= 0 {
		return nil, fmt.Errorf("dirichlet demand matrix requires positive ranks, got %d", ranks)
	}
	if !finitePositive(totalTokens) {
		return nil, fmt.Errorf("dirichlet total tokens must be positive and finite, got %v", totalTokens)
	}
	if !finitePositive(alpha) {
		return nil, fmt.Errorf("dirichlet alpha must be positive and finite, got %v", alpha)
	}
	d, err := NewDemandMatrix(ranks, ranks)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(seed))
	rowBudget := totalTokens / float64(ranks)
	for i := 0; i < ranks; i++ {
		weights := make([]float64, ranks)
		sum := 0.0
		for j := 0; j < ranks; j++ {
			g := sampleGamma(alpha, rng)
			if math.IsNaN(g) || math.IsInf(g, 0) || g < 0 {
				g = 0
			}
			weights[j] = g
			sum += g
		}
		if sum <= 0 {
			for j := range weights {
				weights[j] = 1.0 / float64(ranks)
			}
		} else {
			for j := range weights {
				weights[j] /= sum
			}
		}
		for j := 0; j < ranks; j++ {
			d.Values[i][j] = rowBudget * weights[j]
		}
	}
	d.Kind = "dirichlet"
	d.TotalTokens = totalTokens
	d.Alpha = alpha
	d.Seed = seed
	return d, nil
}

// sampleGamma draws a Gamma(shape, 1) variate using the Marsaglia-Tsang
// squeeze method, including the shape < 1 boost.
func sampleGamma(shape float64, rng *rand.Rand) float64 {
	if shape < 1 {
		u := rng.Float64()
		if u <= 0 {
			u = math.SmallestNonzeroFloat64
		}
		return sampleGamma(shape+1, rng) * math.Pow(u, 1.0/shape)
	}
	d := shape - 1.0/3.0
	c := 1.0 / math.Sqrt(9.0*d)
	for {
		x := rng.NormFloat64()
		v := 1.0 + c*x
		if v <= 0 {
			continue
		}
		v = v * v * v
		u := rng.Float64()
		if u <= 0 {
			u = math.SmallestNonzeroFloat64
		}
		if u < 1.0-0.0331*x*x*x*x {
			return d * v
		}
		if math.Log(u) < 0.5*x*x+d*(1.0-v+math.Log(v)) {
			return d * v
		}
	}
}
