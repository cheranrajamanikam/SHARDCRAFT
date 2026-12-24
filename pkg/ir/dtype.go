package ir

import (
	"fmt"
	"strings"
)

// DType is a scalar element type supported by the SHARDCRAFT tensor IR.
type DType string

const (
	FP32  DType = "FP32"
	BF16  DType = "BF16"
	FP16  DType = "FP16"
	FP8   DType = "FP8"
	FP4   DType = "FP4"
	INT32 DType = "INT32"
	INT64 DType = "INT64"
	BOOL  DType = "BOOL"
)

// Bytes returns the storage footprint of one scalar in bytes. FP4 is packed at
// 4 bits per element and therefore contributes 0.5 bytes.
func (d DType) Bytes() float64 {
	switch d {
	case FP32, INT32:
		return 4
	case BF16, FP16:
		return 2
	case FP8, BOOL:
		return 1
	case FP4:
		return 0.5
	case INT64:
		return 8
	default:
		return 4
	}
}

// AccumulatorBytes returns the bytes used by a high-precision accumulation
// register or buffer for this dtype.
func (d DType) AccumulatorBytes() float64 {
	if d == FP32 || d == INT32 || d == INT64 || d == FP4 || d == FP8 || d == FP16 || d == BF16 {
		return 4
	}
	return 4
}

// IsFloat reports whether the dtype is a floating point format.
func (d DType) IsFloat() bool {
	switch d {
	case FP32, BF16, FP16, FP8, FP4:
		return true
	default:
		return false
	}
}

// ParseDType accepts canonical names as well as StableHLO/MLIR spellings.
func ParseDType(s string) (DType, error) {
	n := strings.ToUpper(strings.TrimSpace(s))
	n = strings.TrimPrefix(n, "!")
	switch n {
	case "FP32", "F32", "FLOAT32", "FLOAT":
		return FP32, nil
	case "BF16", "BFLOAT16":
		return BF16, nil
	case "FP16", "F16", "FLOAT16", "HALF":
		return FP16, nil
	case "FP8", "F8", "F8E4M3", "F8E4M3FN", "F8E5M2", "FLOAT8":
		return FP8, nil
	case "FP4", "F4", "F4E2M1", "FLOAT4":
		return FP4, nil
	case "INT32", "I32", "S32":
		return INT32, nil
	case "INT64", "I64", "S64":
		return INT64, nil
	case "BOOL", "I1", "PRED":
		return BOOL, nil
	default:
		return "", fmt.Errorf("unknown dtype %q", s)
	}
}

// MLIRName returns the StableHLO-style spelling used by tensor types.
func (d DType) MLIRName() string {
	switch d {
	case FP32:
		return "f32"
	case BF16:
		return "bf16"
	case FP16:
		return "f16"
	case FP8:
		return "f8e4m3fn"
	case FP4:
		return "f4e2m1"
	case INT32:
		return "i32"
	case INT64:
		return "i64"
	case BOOL:
		return "i1"
	default:
		return "f32"
	}
}
