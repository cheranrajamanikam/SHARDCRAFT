package ir

import (
	"fmt"
	"strings"
)

// MeshAxis is one named dimension of a logical device mesh.
type MeshAxis struct {
	Name string `json:"name" yaml:"name"`
	Size int    `json:"size" yaml:"size"`
}

// DeviceMesh is a named Cartesian mesh, e.g. <["data"=3, "tensor"=8, "pipeline"=3]>.
type DeviceMesh struct {
	Name string     `json:"name" yaml:"name"`
	Axes []MeshAxis `json:"axes" yaml:"axes"`
}

// NumDevices returns the product of all axis sizes.
func (m DeviceMesh) NumDevices() int {
	if len(m.Axes) == 0 {
		return 0
	}
	n := 1
	for _, a := range m.Axes {
		if a.Size <= 0 {
			return 0
		}
		n *= a.Size
	}
	return n
}

// Axis looks up an axis by name.
func (m DeviceMesh) Axis(name string) (MeshAxis, bool) {
	for _, a := range m.Axes {
		if a.Name == name {
			return a, true
		}
	}
	return MeshAxis{}, false
}

// AxisIndex returns the position of name in the mesh, or -1.
func (m DeviceMesh) AxisIndex(name string) int {
	for i, a := range m.Axes {
		if a.Name == name {
			return i
		}
	}
	return -1
}

// AxisNames returns axis names in declaration order.
func (m DeviceMesh) AxisNames() []string {
	out := make([]string, len(m.Axes))
	for i, a := range m.Axes {
		out[i] = a.Name
	}
	return out
}

// Validate checks uniqueness and positivity of axes.
func (m DeviceMesh) Validate() error {
	if len(m.Axes) == 0 {
		return fmt.Errorf("device mesh has no axes")
	}
	seen := map[string]bool{}
	for _, a := range m.Axes {
		if strings.TrimSpace(a.Name) == "" {
			return fmt.Errorf("mesh axis has empty name")
		}
		if a.Size <= 0 {
			return fmt.Errorf("mesh axis %q has non-positive size %d", a.Name, a.Size)
		}
		if seen[a.Name] {
			return fmt.Errorf("duplicate mesh axis %q", a.Name)
		}
		seen[a.Name] = true
	}
	return nil
}

// AxisProduct multiplies the sizes of the given axes, rejecting unknown or
// repeated axes.
func (m DeviceMesh) AxisProduct(names []string) (int, error) {
	seen := map[string]bool{}
	product := 1
	for _, name := range names {
		if seen[name] {
			return 0, fmt.Errorf("axis %q repeated in the same tensor dimension", name)
		}
		seen[name] = true
		a, ok := m.Axis(name)
		if !ok {
			return 0, fmt.Errorf("unknown mesh axis %q", name)
		}
		product *= a.Size
	}
	return product, nil
}

// FormatMeshDecl renders the canonical sdy.mesh declaration.
func (m DeviceMesh) FormatMeshDecl() string {
	parts := make([]string, len(m.Axes))
	for i, a := range m.Axes {
		parts[i] = fmt.Sprintf("%q=%d", a.Name, a.Size)
	}
	return fmt.Sprintf("sdy.mesh @%s = <[%s]>", m.Name, strings.Join(parts, ", "))
}
