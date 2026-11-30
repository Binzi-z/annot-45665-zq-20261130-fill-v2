// Command scale measures the cost of reusing the accumulated elimination
// state when one row of a linear transform changes, against eliminating the
// whole updated matrix from scratch after every replacement.
//
// Usage:
//
//	go run ./cmd/scale [-out scale.json]
package main

import (
	"flag"
	"fmt"
	"os"

	"example.com/defensive/task45665"
)

func main() {
	out := flag.String("out", "-", "output JSON path (- for stdout)")
	flag.Parse()
	results := make([]fixture.ScaleResult, 0)
	for _, fx := range fixture.DefaultScaleFixtures() {
		res, err := fixture.RunScaleFixture(fx)
		if err != nil {
			fmt.Fprintf(os.Stderr, "scale p=%d n=%d: %v\n", fx.Field, fx.Size, err)
			os.Exit(1)
		}
		if !res.InvariantHeld {
			fmt.Fprintf(os.Stderr, "invariant failed for p=%d n=%d\n", fx.Field, fx.Size)
			os.Exit(1)
		}
		results = append(results, res)
		fmt.Fprintf(os.Stderr,
			"GF(%2d) n=%3d updates=%3d | full ops=%-8d incremental ops=%-8d ops speedup=%5.2fx | wall %5.2fx\n",
			res.Field, res.Size, res.Updates, res.FullOpsTotal, res.IncrementalOpsTotal,
			res.SpeedupOps, res.SpeedupWallClock)
	}
	if err := fixture.WriteJSON(*out, results); err != nil {
		fmt.Fprintf(os.Stderr, "write: %v\n", err)
		os.Exit(1)
	}
}
