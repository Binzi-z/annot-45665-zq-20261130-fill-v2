// Command verify independently re-checks every certificate inside an audit
// report produced by cmd/audit. It deliberately shares only the field/rank
// primitives of the fixture package and re-derives every claim from the
// scenario embedded in the report; scripts/verify_cert.py is the same check in
// a different language for cross-program validation.
//
// Usage:
//
//	go run ./cmd/verify -in report.json
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"example.com/defensive/task45665"
)

func main() {
	in := flag.String("in", "", "path to an audit report JSON file")
	flag.Parse()
	if *in == "" {
		fmt.Fprintln(os.Stderr, "missing -in report file")
		os.Exit(2)
	}
	data, err := os.ReadFile(*in)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read: %v\n", err)
		os.Exit(1)
	}
	var reports []fixture.AuditFile
	if err := json.Unmarshal(data, &reports); err != nil {
		// Tolerate a single-object report.
		var one fixture.AuditFile
		if err2 := json.Unmarshal(data, &one); err2 != nil {
			fmt.Fprintf(os.Stderr, "parse: %v\n", err)
			os.Exit(1)
		}
		reports = []fixture.AuditFile{one}
	}
	failures := 0
	for ri, af := range reports {
		for ci, c := range af.RelationCerts {
			if err := fixture.VerifyRelationCertificate(af.Scenario, c); err != nil {
				fmt.Fprintf(os.Stderr, "report %d relation cert %d INVALID: %v\n", ri, ci, err)
				failures++
			} else {
				fmt.Fprintf(os.Stdout, "report %d relation cert %d OK (%d rows, touched private %v)\n",
					ri, ci, len(c.RowIndices), c.TouchedPrivateCols)
			}
		}
		for ci, c := range af.RankCerts {
			if err := fixture.VerifyRankCertificate(af.Scenario, c); err != nil {
				fmt.Fprintf(os.Stderr, "report %d rank cert %d INVALID: %v\n", ri, ci, err)
				failures++
			} else {
				fmt.Fprintf(os.Stdout, "report %d rank cert %d OK (%d rows determine private %v)\n",
					ri, ci, len(c.RowIndices), c.DeterminedPrivCols)
			}
		}
	}
	if failures > 0 {
		os.Exit(1)
	}
	fmt.Println("all certificates verified")
}
