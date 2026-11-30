// Package fixture implements a pure-data audit of linear encodings over small
// finite fields. The audit decides whether the joint projection of a form's
// published state strings still leaves every private coordinate free once the
// public coordinates are fixed, and produces independently checkable linear
// certificates whenever that is not the case.
//
// Only prime fields GF(p) are supported. On a prime field every field element
// is represented by its canonical residue 0..p-1, which keeps the whole
// pipeline (including the JSON certificates) trivially auditable by hand or by
// any other programming language.
package fixture

import (
	"fmt"
)

// Field is the prime finite field GF(P) with P prime.
type Field struct {
	P int
}

// NewField validates that p is a small prime and returns GF(p). The bound is
// deliberately conservative: exhaustive enumeration is only used for small
// fields and small forms.
func NewField(p int) (Field, error) {
	if p < 2 {
		return Field{}, fmt.Errorf("field characteristic %d is not prime", p)
	}
	if p > 1_000_003 {
		return Field{}, fmt.Errorf("field characteristic %d is too large for the small-field audit", p)
	}
	for d := 2; d*d <= p; d++ {
		if p%d == 0 {
			return Field{}, fmt.Errorf("field characteristic %d is not prime", p)
		}
	}
	return Field{P: p}, nil
}

// Mod reduces x to the unique representative 0..P-1.
func (f Field) Mod(x int) int {
	r := x % f.P
	if r < 0 {
		r += f.P
	}
	return r
}

// Add returns a+b in GF(P).
func (f Field) Add(a, b int) int { return f.Mod(a + b) }

// Sub returns a-b in GF(P).
func (f Field) Sub(a, b int) int { return f.Mod(a - b) }

// Neg returns -a in GF(P).
func (f Field) Neg(a int) int { return f.Mod(-a) }

// Mul returns a*b in GF(P).
func (f Field) Mul(a, b int) int { return f.Mod(a * b) }

// Inv returns the multiplicative inverse of a. It panics on zero because an
// inverse of zero is a programming error rather than a data error.
func (f Field) Inv(a int) int {
	a = f.Mod(a)
	if a == 0 {
		panic("fixture: inverse of zero")
	}
	// Fermat: a^(p-2) = a^-1 (mod p). p is small in every supported case.
	return f.pow(a, f.P-2)
}

// Div returns a/b in GF(P); b must be non-zero.
func (f Field) Div(a, b int) int { return f.Mul(a, f.Inv(b)) }

func (f Field) pow(base, exp int) int {
	result := 1
	for exp > 0 {
		if exp&1 == 1 {
			result = f.Mul(result, base)
		}
		base = f.Mul(base, base)
		exp >>= 1
	}
	return result
}
