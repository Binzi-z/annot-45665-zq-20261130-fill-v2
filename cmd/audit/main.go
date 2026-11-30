// Command audit runs the joint-projection leakage audit over one or more
// scenario JSON files and emits a machine-readable report plus independently
// verifiable certificates.
//
// Usage:
//
//	go run ./cmd/audit -in scenario.json [-out report.json] [-exhaustive]
//
// The input may be a full ScenarioFile, a single legacy
// {field,map,observations} object, or the shipped fixture.json envelope.
package main

import (
	"flag"
	"fmt"
	"os"

	"example.com/defensive/task45665"
)

func main() {
	in := flag.String("in", "", "path to a scenario JSON file")
	out := flag.String("out", "-", "output report path (- for stdout)")
	withExhaustive := flag.Bool("exhaustive", true, "attach the brute-force cross-check when the form is small enough")
	flag.Parse()
	if *in == "" {
		fmt.Fprintln(os.Stderr, "missing -in scenario file")
		os.Exit(2)
	}
	files, err := fixture.LoadScenarioFile(*in)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load: %v\n", err)
		os.Exit(1)
	}
	results := make([]fixture.AuditFile, 0, len(files))
	failures := 0
	for _, sf := range files {
		af, err := fixture.BuildAuditFile(sf.Title, sf.Scenario, *withExhaustive)
		if err != nil {
			fmt.Fprintf(os.Stderr, "audit %q: %v\n", sf.Title, err)
			failures++
			continue
		}
		// Every emitted certificate must self-verify before publication.
		for _, c := range af.RelationCerts {
			if err := fixture.VerifyRelationCertificate(sf.Scenario, c); err != nil {
				fmt.Fprintf(os.Stderr, "relation certificate self-check failed: %v\n", err)
				failures++
			}
		}
		for _, c := range af.RankCerts {
			if err := fixture.VerifyRankCertificate(sf.Scenario, c); err != nil {
				fmt.Fprintf(os.Stderr, "rank certificate self-check failed: %v\n", err)
				failures++
			}
		}
		results = append(results, af)
		verdict := "SAFE"
		if af.Report.Leak {
			verdict = "LEAK"
		}
		fmt.Fprintf(os.Stderr, "%-40s %s  free_private_dim=%d fibre=%s min_determining=%d min_circuit=%d\n",
			sf.Title, verdict, af.Report.FreePrivateDim, af.Report.FibreSize,
			af.Report.MinDeterminingSize, af.Report.MinCircuitSize)
	}
	payload := results
	if len(results) == 1 {
		payload = results
	}
	if err := fixture.WriteJSON(*out, payload); err != nil {
		fmt.Fprintf(os.Stderr, "write: %v\n", err)
		os.Exit(1)
	}
	if failures > 0 {
		os.Exit(1)
	}
}
