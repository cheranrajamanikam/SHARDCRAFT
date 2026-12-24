package ir

import (
	"fmt"
	"strings"
)

// OpKind enumerates the StableHLO subset lowered through SHARDCRAFT.
type OpKind string

const (
	OpDotGeneral     OpKind = "dot_general"
	OpConvolution    OpKind = "convolution"
	OpElementwise    OpKind = "elementwise"
	OpReduce         OpKind = "reduce"
	OpTranspose      OpKind = "transpose"
	OpReshape        OpKind = "reshape"
	OpBroadcastInDim OpKind = "broadcast_in_dim"
	OpGather         OpKind = "gather"
	OpScatter        OpKind = "scatter"
	OpMoERouter      OpKind = "moe_router"
	OpFlashAttention OpKind = "flash_attention"
	OpLayerNorm      OpKind = "layer_norm"
	OpSoftmax        OpKind = "softmax"
	OpParameter      OpKind = "parameter"
)

// OpMetadata captures compiler traits used by propagation and scheduling.
type OpMetadata struct {
	Kind           OpKind
	Traits         []string
	PropagationPri int
	OverlapClass   string
	NeedsReduction bool
}

var opMetaTable = map[OpKind]OpMetadata{
	OpElementwise:    {OpElementwise, []string{"elementwise", "pointwise"}, 0, "compute", false},
	OpLayerNorm:      {OpLayerNorm, []string{"elementwise", "reduction", "normalization"}, 1, "memory", true},
	OpSoftmax:        {OpSoftmax, []string{"elementwise", "reduction", "normalization"}, 1, "memory", true},
	OpTranspose:      {OpTranspose, []string{"layout"}, 1, "memory", false},
	OpReshape:        {OpReshape, []string{"layout"}, 1, "memory", false},
	OpBroadcastInDim: {OpBroadcastInDim, []string{"layout", "broadcast"}, 1, "memory", false},
	OpGather:         {OpGather, []string{"layout", "gather"}, 2, "memory", false},
	OpScatter:        {OpScatter, []string{"layout", "scatter"}, 2, "memory", false},
	OpReduce:         {OpReduce, []string{"reduction"}, 2, "memory", true},
	OpConvolution:    {OpConvolution, []string{"contraction", "convolution"}, 3, "compute", true},
	OpDotGeneral:     {OpDotGeneral, []string{"contraction", "matmul"}, 3, "compute", true},
	OpFlashAttention: {OpFlashAttention, []string{"contraction", "attention"}, 4, "compute", true},
	OpMoERouter:      {OpMoERouter, []string{"contraction", "moe", "router"}, 4, "compute", true},
	OpParameter:      {OpParameter, []string{"source"}, 0, "memory", false},
}

// Metadata returns traits for an op kind.
func (k OpKind) Metadata() OpMetadata {
	if m, ok := opMetaTable[k]; ok {
		return m
	}
	return OpMetadata{Kind: k, Traits: []string{"unknown"}, PropagationPri: 5, OverlapClass: "compute"}
}

// HasTrait reports whether the op kind carries the named trait.
func (k OpKind) HasTrait(trait string) bool {
	for _, t := range k.Metadata().Traits {
		if t == trait {
			return true
		}
	}
	return false
}

// PropagationPriority orders ops inside a propagation round: elementwise and
// layout ops resolve before reductions, contractions, attention, and MoE.
func (k OpKind) PropagationPriority() int { return k.Metadata().PropagationPri }

// IsElementwise reports whether the op is pointwise.
func (k OpKind) IsElementwise() bool { return k.HasTrait("elementwise") }

// IsContraction reports whether the op performs matrix multiplication math.
func (k OpKind) IsContraction() bool { return k.HasTrait("contraction") }

// IsReduction reports whether the op reduces over one or more dimensions.
func (k OpKind) IsReduction() bool { return k.Metadata().NeedsReduction }

// String returns the canonical spelling.
func (k OpKind) String() string { return string(k) }

// ParseOpKind resolves canonical kinds and StableHLO mnemonic variants.
func ParseOpKind(s string) (OpKind, error) {
	n := strings.ToLower(strings.TrimSpace(s))
	n = strings.TrimPrefix(n, "stablehlo.")
	n = strings.TrimPrefix(n, "sdy.")
	n = strings.TrimPrefix(n, "shardcraft.")
	switch n {
	case "dot_general", "dot", "matmul":
		return OpDotGeneral, nil
	case "convolution", "conv":
		return OpConvolution, nil
	case "elementwise", "add", "multiply", "mul", "subtract", "maximum", "minimum", "negate", "tanh", "exponential", "exp", "sine", "cosine", "abs", "relu", "silu", "gelu":
		return OpElementwise, nil
	case "reduce", "sum", "reduce_sum":
		return OpReduce, nil
	case "transpose":
		return OpTranspose, nil
	case "reshape", "dynamic_reshape":
		return OpReshape, nil
	case "broadcast_in_dim", "broadcast":
		return OpBroadcastInDim, nil
	case "gather":
		return OpGather, nil
	case "scatter":
		return OpScatter, nil
	case "moe_router", "router", "moe_dispatch":
		return OpMoERouter, nil
	case "flash_attention", "attention", "scaled_dot_product_attention":
		return OpFlashAttention, nil
	case "layer_norm", "rms_norm", "layernorm":
		return OpLayerNorm, nil
	case "softmax":
		return OpSoftmax, nil
	case "parameter":
		return OpParameter, nil
	default:
		return "", fmt.Errorf("unknown tensor op kind %q", s)
	}
}

// AttrString reads a string attribute.
func (op *GraphOp) AttrString(key, fallback string) string {
	if op == nil || op.Attrs == nil {
		return fallback
	}
	v, ok := op.Attrs[key]
	if !ok {
		return fallback
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprint(v)
}

// AttrBool reads a boolean attribute, accepting bool and string spellings.
func (op *GraphOp) AttrBool(key string, fallback bool) bool {
	if op == nil || op.Attrs == nil {
		return fallback
	}
	v, ok := op.Attrs[key]
	if !ok {
		return fallback
	}
	switch t := v.(type) {
	case bool:
		return t
	case string:
		return strings.EqualFold(t, "true") || t == "1"
	default:
		return fallback
	}
}

// AttrInt reads an integer attribute.
func (op *GraphOp) AttrInt(key string, fallback int) int {
	vals := op.AttrInts(key)
	if len(vals) == 0 {
		return fallback
	}
	return vals[0]
}

// AttrInts reads an int or list-of-int attribute into a flat slice.
func (op *GraphOp) AttrInts(key string) []int {
	if op == nil || op.Attrs == nil {
		return nil
	}
	v, ok := op.Attrs[key]
	if !ok {
		return nil
	}
	return anyToInts(v)
}

// AttrIntMatrix reads a list-of-lists of ints, e.g. contracting_dims.
func (op *GraphOp) AttrIntMatrix(key string) [][]int {
	if op == nil || op.Attrs == nil {
		return nil
	}
	v, ok := op.Attrs[key]
	if !ok {
		return nil
	}
	switch t := v.(type) {
	case [][]int:
		return t
	case []any:
		out := make([][]int, 0, len(t))
		for _, row := range t {
			out = append(out, anyToInts(row))
		}
		return out
	}
	return nil
}

// AttrFloat reads a float attribute.
func (op *GraphOp) AttrFloat(key string, fallback float64) float64 {
	if op == nil || op.Attrs == nil {
		return fallback
	}
	v, ok := op.Attrs[key]
	if !ok {
		return fallback
	}
	switch t := v.(type) {
	case float64:
		return t
	case float32:
		return float64(t)
	case int:
		return float64(t)
	case int64:
		return float64(t)
	}
	return fallback
}

// AttrStrings reads a string list attribute.
func (op *GraphOp) AttrStrings(key string) []string {
	if op == nil || op.Attrs == nil {
		return nil
	}
	v, ok := op.Attrs[key]
	if !ok {
		return nil
	}
	switch t := v.(type) {
	case []string:
		return t
	case []any:
		out := make([]string, 0, len(t))
		for _, x := range t {
			out = append(out, fmt.Sprint(x))
		}
		return out
	}
	return nil
}

func anyToInts(v any) []int {
	switch t := v.(type) {
	case []int:
		return append([]int(nil), t...)
	case []int64:
		out := make([]int, len(t))
		for i, x := range t {
			out[i] = int(x)
		}
		return out
	case []float64:
		out := make([]int, len(t))
		for i, x := range t {
			out[i] = int(x)
		}
		return out
	case []any:
		out := make([]int, 0, len(t))
		for _, x := range t {
			out = append(out, anyToInts(x)...)
		}
		return out
	case int:
		return []int{t}
	case int64:
		return []int{int(t)}
	case float64:
		return []int{int(t)}
	}
	return nil
}
