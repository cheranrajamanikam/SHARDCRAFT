package ir

import (
	"fmt"
	"strconv"
	"strings"
)

// TensorShape is an ordered list of dimension extents in elements.
type TensorShape []int64

// NewShape constructs a validated shape from variadic extents.
func NewShape(dims ...int64) TensorShape {
	return append(TensorShape(nil), dims...)
}

// Rank returns the number of dimensions.
func (s TensorShape) Rank() int { return len(s) }

// Dim returns the extent of dimension i, or 0 when out of range.
func (s TensorShape) Dim(i int) int64 {
	if i < 0 || i >= len(s) {
		return 0
	}
	return s[i]
}

// NumElements returns the total element count. A scalar has one element.
func (s TensorShape) NumElements() int64 {
	n := int64(1)
	for _, d := range s {
		if d <= 0 {
			return 0
		}
		n *= d
	}
	return n
}

// Bytes returns the storage footprint for dtype.
func (s TensorShape) Bytes(dtype DType) float64 {
	return float64(s.NumElements()) * dtype.Bytes()
}

// Equal reports whether two shapes have identical extents.
func (s TensorShape) Equal(other TensorShape) bool {
	if len(s) != len(other) {
		return false
	}
	for i := range s {
		if s[i] != other[i] {
			return false
		}
	}
	return true
}

// Validate checks that every extent is strictly positive.
func (s TensorShape) Validate() error {
	for i, d := range s {
		if d <= 0 {
			return fmt.Errorf("dimension %d has non-positive extent %d", i, d)
		}
	}
	return nil
}

// Product returns the product of the selected dimensions, ignoring out-of-range
// indices. It is used by dot_general and collective volume estimators.
func (s TensorShape) Product(indices ...int) int64 {
	n := int64(1)
	for _, i := range indices {
		if i >= 0 && i < len(s) {
			n *= s[i]
		}
	}
	return n
}

// Without returns a new shape with the dimensions at the excluded indices removed.
func (s TensorShape) Without(excluded ...int) TensorShape {
	skip := map[int]bool{}
	for _, i := range excluded {
		skip[i] = true
	}
	out := make(TensorShape, 0, len(s))
	for i, d := range s {
		if !skip[i] {
			out = append(out, d)
		}
	}
	return out
}

// String renders extents in the familiar 4x4096x8192 form.
func (s TensorShape) String() string {
	if len(s) == 0 {
		return "scalar"
	}
	parts := make([]string, len(s))
	for i, d := range s {
		parts[i] = strconv.FormatInt(d, 10)
	}
	return strings.Join(parts, "x")
}

// DimSize names a symbolic dimension. Named dimensions are surfaced in the IR
// debugger while TensorShape remains compact for arithmetic.
type DimSize struct {
	Name string `json:"name" yaml:"name"`
	Size int64  `json:"size" yaml:"size"`
}

// LocalExtent divides an extent across the product of sharding axes and reports
// whether the split is exact.
func LocalExtent(extent int64, axisProduct int) (int64, bool) {
	if axisProduct <= 0 {
		return 0, false
	}
	if extent%int64(axisProduct) != 0 {
		return extent / int64(axisProduct), false
	}
	return extent / int64(axisProduct), true
}
