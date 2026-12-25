package sim

import (
	"math"
	"math/rand"
	"sort"
)

// SeededRNG provides deterministic jitter, skew, and fault sampling so
// repeated simulations with the same seed produce bit-identical timelines.
type SeededRNG struct {
	seed uint64
	rng  *rand.Rand
}

// NewSeededRNG creates a generator from an explicit unsigned seed.
func NewSeededRNG(seed uint64) *SeededRNG {
	return &SeededRNG{seed: seed, rng: rand.New(rand.NewSource(int64(seed)))}
}

// Seed returns the generator's original seed.
func (r *SeededRNG) Seed() uint64 {
	if r == nil {
		return 0
	}
	return r.seed
}

// Float64 returns a uniform value in [0,1).
func (r *SeededRNG) Float64() float64 {
	if r == nil {
		return 0.5
	}
	return r.rng.Float64()
}

// Intn returns a uniform integer in [0,n).
func (r *SeededRNG) Intn(n int) int {
	if r == nil || n <= 0 {
		return 0
	}
	return r.rng.Intn(n)
}

// JitterNs perturbs baseNs by up to +/- maxJitterNs, clamped at zero.
func (r *SeededRNG) JitterNs(baseNs, maxJitterNs float64) float64 {
	if r == nil || maxJitterNs <= 0 {
		return math.Max(0, baseNs)
	}
	delta := (r.Float64()*2 - 1) * maxJitterNs
	return math.Max(0, baseNs+delta)
}

// SkewFactor draws a positive multiplicative skew centered near mean with
// bounded spread (0..spread).
func (r *SeededRNG) SkewFactor(mean, spread float64) float64 {
	if mean <= 0 {
		mean = 1
	}
	if spread < 0 {
		spread = 0
	}
	return mean * (1 + (r.Float64()*2-1)*spread)
}

// Shuffle deterministically permutes n indices using swap.
func (r *SeededRNG) Shuffle(n int, swap func(i, j int)) {
	if r == nil || n <= 1 {
		return
	}
	r.rng.Shuffle(n, swap)
}

// Fork derives an independent deterministic substream from a salt.
func (r *SeededRNG) Fork(salt uint64) *SeededRNG {
	seed := r.Seed()
	// SplitMix64-style mixing avoids correlated substreams.
	x := seed ^ (salt + 0x9e3779b97f4a7c15)
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return NewSeededRNG(x ^ (x >> 31))
}

// DeterministicKeys returns n sorted synthetic flow keys for ECMP tests.
func DeterministicKeys(seed uint64, n int) []string {
	rng := NewSeededRNG(seed)
	keys := make([]string, n)
	for i := range keys {
		keys[i] = "flow-" + itoaSim(rng.Intn(1<<30))
	}
	sort.Strings(keys)
	return keys
}

func itoaSim(v int) string {
	if v == 0 {
		return "0"
	}
	s := ""
	for v > 0 {
		s = string(rune('0'+v%10)) + s
		v /= 10
	}
	return s
}

// SetSeed attaches a seeded RNG to a simulator for reproducible chaos runs.
func (s *Simulator) SetSeed(seed uint64) *SeededRNG {
	s.RNG = NewSeededRNG(seed)
	return s.RNG
}
