package fixture_test

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"example.com/defensive/task45665"
)

// buildTool compiles one cmd/* binary into t.TempDir() and returns its path.
func buildTool(t *testing.T, name string) string {
	t.Helper()
	binary := filepath.Join(t.TempDir(), name+".exe")
	cmd := exec.Command("go", "build", "-o", binary, "./cmd/"+name)
	cmd.Dir = repoRoot(t)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build %s: %v\n%s", name, err, out)
	}
	return binary
}

func repoRoot(t *testing.T) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	return filepath.Dir(file)
}

func run(t *testing.T, binary string, args ...string) (string, string) {
	t.Helper()
	cmd := exec.Command(binary, args...)
	cmd.Dir = repoRoot(t)
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("%s %v: %v\nstderr=%s", binary, args, err, stderr.String())
	}
	return stdout.String(), stderr.String()
}

func TestCLIAuditVerifyScaleAndPython(t *testing.T) {
	root := repoRoot(t)
	auditBin := buildTool(t, "audit")
	verifyBin := buildTool(t, "verify")
	scaleBin := buildTool(t, "scale")

	reportPath := filepath.Join(t.TempDir(), "report.json")
	scalePath := filepath.Join(t.TempDir(), "scale.json")

	// audit over the revocation fixture (contains both certificate kinds).
	_, stderr := run(t, auditBin,
		"-in", filepath.Join(root, "testdata", "revocation.json"),
		"-out", reportPath)
	if !strings.Contains(stderr, "LEAK") {
		t.Fatalf("audit stderr missing LEAK verdict: %s", stderr)
	}

	// The report parses into the documented shape.
	data, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	var wrapped []fixture.AuditFile
	if err := json.Unmarshal(data, &wrapped); err != nil {
		t.Fatalf("report is not a JSON array of AuditFile: %v", err)
	}
	if len(wrapped) != 1 || len(wrapped[0].RelationCerts) == 0 || len(wrapped[0].RankCerts) == 0 {
		t.Fatalf("report missing certificates: %s", data)
	}
	if wrapped[0].Exhaustive == nil {
		t.Fatal("small-form report must include the exhaustive cross-check")
	}

	// verify (Go, independent main but same package primitives).
	stdout, _ := run(t, verifyBin, "-in", reportPath)
	if !strings.Contains(stdout, "all certificates verified") {
		t.Fatalf("verify output unexpected: %s", stdout)
	}

	// audit also accepts the legacy fixture.json envelope.
	legacyReport := filepath.Join(t.TempDir(), "legacy.json")
	run(t, auditBin, "-in", filepath.Join(root, "fixture.json"), "-out", legacyReport)
	run(t, verifyBin, "-in", legacyReport)

	// scale fixture: invariants hold and reuse saves field work.
	_, scaleStderr := run(t, scaleBin, "-out", scalePath)
	scaleData, err := os.ReadFile(scalePath)
	if err != nil {
		t.Fatal(err)
	}
	var scaleResults []fixture.ScaleResult
	if err := json.Unmarshal(scaleData, &scaleResults); err != nil {
		t.Fatalf("scale output: %v", err)
	}
	if len(scaleResults) == 0 {
		t.Fatal("scale produced no rows")
	}
	for _, r := range scaleResults {
		if !r.InvariantHeld {
			t.Fatalf("invariant failed at size %d", r.Size)
		}
		if r.IncrementalOpsTotal >= r.FullOpsTotal {
			t.Fatalf("incremental path did not save operations at size %d: %d >= %d",
				r.Size, r.IncrementalOpsTotal, r.FullOpsTotal)
		}
	}
	t.Logf("scale stderr:\n%s", scaleStderr)

	// Cross-language verifier: run only when a Python interpreter is present.
	python, pyErr := exec.LookPath("python")
	if pyErr != nil {
		python, pyErr = exec.LookPath("python3")
	}
	if pyErr != nil {
		t.Skip("no python interpreter found; skipping cross-language verification")
	}
	cmd := exec.Command(python, filepath.Join(root, "scripts", "verify_cert.py"), reportPath)
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python verifier: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "independently") {
		t.Fatalf("python verifier output unexpected: %s", out)
	}
}
