package parser

import (
	"strconv"
	"strings"
)

// Diagnostic is a structured syntax or semantic error with source location.
type Diagnostic struct {
	Severity   string `json:"severity"`
	Line       int    `json:"line"`
	Column     int    `json:"column"`
	Message    string `json:"message"`
	SourceLine string `json:"source_line,omitempty"`
}

// Error renders "line:column: message".
func (d Diagnostic) Error() string {
	return d.LineCol() + ": " + d.Message
}

// LineCol returns the compact line:column location.
func (d Diagnostic) LineCol() string {
	return strconv.Itoa(d.Line) + ":" + strconv.Itoa(d.Column)
}

// Format renders the diagnostic with a source snippet and caret underline.
func (d Diagnostic) Format() string {
	if d.SourceLine == "" {
		return d.Error()
	}
	col := d.Column
	if col < 1 {
		col = 1
	}
	pad := strings.Repeat(" ", col-1)
	sev := d.Severity
	if sev == "" {
		sev = "error"
	}
	return d.Error() + " [" + sev + "]\n  " + d.SourceLine + "\n  " + pad + "^"
}

// Diagnostics is an ordered collection of parser diagnostics.
type Diagnostics []Diagnostic

// Error implements error, listing up to four formatted diagnostics.
func (d Diagnostics) Error() string {
	if len(d) == 0 {
		return ""
	}
	limit := len(d)
	if limit > 4 {
		limit = 4
	}
	parts := make([]string, 0, limit+1)
	for i := 0; i < limit; i++ {
		parts = append(parts, d[i].Format())
	}
	if len(d) > limit {
		parts = append(parts, "and "+strconv.Itoa(len(d)-limit)+" more diagnostics")
	}
	return strings.Join(parts, "\n")
}

// Err returns nil when no diagnostics exist.
func (d Diagnostics) Err() error {
	if len(d) == 0 {
		return nil
	}
	return d
}

// HasErrors reports whether any diagnostic is an error (warnings ignored).
func (d Diagnostics) HasErrors() bool {
	for _, x := range d {
		if x.Severity == "" || x.Severity == "error" {
			return true
		}
	}
	return false
}

// ByLine filters diagnostics at a source line.
func (d Diagnostics) ByLine(line int) Diagnostics {
	var out Diagnostics
	for _, x := range d {
		if x.Line == line {
			out = append(out, x)
		}
	}
	return out
}

// ParseError is an alias kept for callers that prefer the explicit name.
type ParseError = Diagnostics

// newDiagnostic builds a diagnostic with its source snippet filled in.
func newDiagnostic(src string, line, col int, msg string) Diagnostic {
	return Diagnostic{Severity: "error", Line: line, Column: col, Message: msg, SourceLine: sourceLine(src, line)}
}

func sourceLine(src string, line int) string {
	if line <= 0 {
		return ""
	}
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	if line-1 >= len(lines) {
		return ""
	}
	return strings.TrimRight(lines[line-1], "\r")
}
