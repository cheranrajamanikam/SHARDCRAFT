package parser

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// TokenKind classifies a token in the StableHLO + Shardy dialect lexer.
type TokenKind int

const (
	TokEOF TokenKind = iota
	TokNewline
	TokIdent
	TokLocalVar
	TokAtName
	TokAttrName
	TokString
	TokNumber
	TokPunct
)

func (k TokenKind) String() string {
	switch k {
	case TokEOF:
		return "eof"
	case TokNewline:
		return "newline"
	case TokIdent:
		return "identifier"
	case TokLocalVar:
		return "ssa-value"
	case TokAtName:
		return "symbol"
	case TokAttrName:
		return "attribute"
	case TokString:
		return "string"
	case TokNumber:
		return "number"
	case TokPunct:
		return "punctuation"
	default:
		return "unknown"
	}
}

// Token is one lexed unit carrying source offsets and line/column coordinates.
type Token struct {
	Kind  TokenKind `json:"kind"`
	Text  string    `json:"text"`
	Line  int       `json:"line"`
	Col   int       `json:"col"`
	Start int       `json:"start"`
	End   int       `json:"end"`
}

// String renders a token for debugging and test failure output.
func (t Token) String() string { return fmt.Sprintf("%s(%q)@%d:%d", t.Kind, t.Text, t.Line, t.Col) }

// LexError captures a low-level lexing failure.
type LexError struct {
	Line    int
	Col     int
	Message string
}

func (e LexError) Error() string { return fmt.Sprintf("%d:%d: %s", e.Line, e.Col, e.Message) }

// Lexer scans MLIR-flavoured StableHLO and sdy dialect source into tokens.
type Lexer struct {
	src    string
	pos    int
	line   int
	col    int
	curly  int
	paren  int
	brack  int
	angle  int
	tokens []Token
	errors []LexError
}

// NewLexer creates a lexer positioned at line 1, column 1.
func NewLexer(src string) *Lexer { return &Lexer{src: src, line: 1, col: 1} }

// Lex tokenizes source. It always returns all tokens scanned up to EOF along
// with any lexical diagnostics; callers should check lexErrors before parsing.
func Lex(src string) ([]Token, []LexError) {
	l := NewLexer(src)
	l.scan()
	return l.tokens, l.errors
}

// Tokens returns the tokens produced so far.
func (l *Lexer) Tokens() []Token { return l.tokens }

func (l *Lexer) scan() {
	if strings.HasPrefix(l.src, "\uFEFF") {
		l.pos += len("\uFEFF")
	}
	for l.pos < len(l.src) {
		ch := l.src[l.pos]
		switch {
		case ch == ' ' || ch == '\t' || ch == '\r':
			l.advanceByte()
		case ch == '\n':
			if l.curly <= 1 && l.paren == 0 && l.brack == 0 && l.angle == 0 {
				l.emit(TokNewline, "\n", l.pos, l.pos+1)
			}
			l.pos++
			l.line++
			l.col = 1
		case ch == '/' && l.peekByte(1) == '/':
			for l.pos < len(l.src) && l.src[l.pos] != '\n' {
				l.advanceByte()
			}
		case ch == '/' && l.peekByte(1) == '*':
			l.skipBlockComment()
		case ch == '"':
			l.scanString()
		case ch == '%':
			l.scanPrefixed(TokLocalVar, '%')
		case ch == '@':
			l.scanPrefixed(TokAtName, '@')
		case ch == '#':
			l.scanPrefixed(TokAttrName, '#')
		case ch == '-' && l.peekByte(1) == '>':
			l.emitAt(TokPunct, "->", 2)
		case isDigit(ch):
			l.scanNumber()
		case isIdentStart(ch):
			l.scanIdent()
		case strings.ContainsRune("()[]{}<>,:=*!?+", rune(ch)):
			l.trackDelimiter(ch, 1)
			l.emitAt(TokPunct, string(ch), 1)
		default:
			r, size := utf8.DecodeRuneInString(l.src[l.pos:])
			l.errors = append(l.errors, LexError{Line: l.line, Col: l.col, Message: fmt.Sprintf("unexpected character %q", r)})
			l.emitAt(TokPunct, string(r), size)
		}
	}
	l.tokens = append(l.tokens, Token{Kind: TokEOF, Text: "", Line: l.line, Col: l.col, Start: l.pos, End: l.pos})
}

func (l *Lexer) skipBlockComment() {
	startLine, startCol := l.line, l.col
	l.advanceByte()
	l.advanceByte()
	for l.pos < len(l.src) {
		if l.src[l.pos] == '*' && l.peekByte(1) == '/' {
			l.advanceByte()
			l.advanceByte()
			return
		}
		if l.src[l.pos] == '\n' {
			l.pos++
			l.line++
			l.col = 1
		} else {
			l.advanceByte()
		}
	}
	l.errors = append(l.errors, LexError{Line: startLine, Col: startCol, Message: "unterminated block comment"})
}

func (l *Lexer) scanString() {
	start, line, col := l.pos, l.line, l.col
	l.advanceByte() // opening quote
	for l.pos < len(l.src) {
		ch := l.src[l.pos]
		if ch == '\\' {
			l.advanceByte()
			if l.pos < len(l.src) {
				l.advanceByte()
			}
			continue
		}
		if ch == '"' {
			l.advanceByte()
			l.tokens = append(l.tokens, Token{Kind: TokString, Text: l.src[start:l.pos], Line: line, Col: col, Start: start, End: l.pos})
			return
		}
		if ch == '\n' {
			l.errors = append(l.errors, LexError{Line: line, Col: col, Message: "unterminated string literal"})
			l.tokens = append(l.tokens, Token{Kind: TokString, Text: l.src[start:l.pos], Line: line, Col: col, Start: start, End: l.pos})
			return
		}
		l.advanceByte()
	}
	l.errors = append(l.errors, LexError{Line: line, Col: col, Message: "unterminated string literal at end of input"})
	l.tokens = append(l.tokens, Token{Kind: TokString, Text: l.src[start:l.pos], Line: line, Col: col, Start: start, End: l.pos})
}

func (l *Lexer) scanPrefixed(kind TokenKind, prefix byte) {
	start, line, col := l.pos, l.line, l.col
	l.advanceByte() // prefix
	bodyStart := l.pos
	for l.pos < len(l.src) {
		r, _ := utf8.DecodeRuneInString(l.src[l.pos:])
		if !(unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '.' || r == '$' || r == '-') {
			break
		}
		l.advanceByte()
	}
	if l.pos == bodyStart {
		l.errors = append(l.errors, LexError{Line: line, Col: col, Message: fmt.Sprintf("expected name after %q", prefix)})
	}
	l.tokens = append(l.tokens, Token{Kind: kind, Text: l.src[start:l.pos], Line: line, Col: col, Start: start, End: l.pos})
}

func (l *Lexer) scanNumber() {
	start, line, col := l.pos, l.line, l.col
	for l.pos < len(l.src) && isDigit(l.src[l.pos]) {
		l.advanceByte()
	}
	if l.pos < len(l.src) && l.src[l.pos] == '.' && isDigit(l.peekByte(1)) {
		l.advanceByte()
		for l.pos < len(l.src) && isDigit(l.src[l.pos]) {
			l.advanceByte()
		}
	}
	if l.pos < len(l.src) && (l.src[l.pos] == 'e' || l.src[l.pos] == 'E') {
		save := l.pos
		l.advanceByte()
		if l.pos < len(l.src) && (l.src[l.pos] == '+' || l.src[l.pos] == '-') {
			l.advanceByte()
		}
		if l.pos < len(l.src) && isDigit(l.src[l.pos]) {
			for l.pos < len(l.src) && isDigit(l.src[l.pos]) {
				l.advanceByte()
			}
		} else {
			// Not an exponent; rewind is awkward with columns, so treat as text only.
			_ = save
		}
	}
	l.tokens = append(l.tokens, Token{Kind: TokNumber, Text: l.src[start:l.pos], Line: line, Col: col, Start: start, End: l.pos})
}

func (l *Lexer) scanIdent() {
	start, line, col := l.pos, l.line, l.col
	for l.pos < len(l.src) {
		r, _ := utf8.DecodeRuneInString(l.src[l.pos:])
		if !(unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '.' || r == '$') {
			break
		}
		l.advanceByte()
	}
	l.tokens = append(l.tokens, Token{Kind: TokIdent, Text: l.src[start:l.pos], Line: line, Col: col, Start: start, End: l.pos})
}

func (l *Lexer) trackDelimiter(ch byte, delta int) {
	switch ch {
	case '{':
		l.curly += delta
	case '}':
		l.curly -= delta
		if l.curly < 0 {
			l.curly = 0
		}
	case '(':
		l.paren += delta
	case ')':
		l.paren -= delta
		if l.paren < 0 {
			l.paren = 0
		}
	case '[':
		l.brack += delta
	case ']':
		l.brack -= delta
		if l.brack < 0 {
			l.brack = 0
		}
	case '<':
		l.angle += delta
	case '>':
		l.angle -= delta
		if l.angle < 0 {
			l.angle = 0
		}
	}
}

func (l *Lexer) emit(kind TokenKind, text string, start, end int) {
	line, col := l.line, l.col
	l.tokens = append(l.tokens, Token{Kind: kind, Text: text, Line: line, Col: col, Start: start, End: end})
}

func (l *Lexer) emitAt(kind TokenKind, text string, size int) {
	start, line, col := l.pos, l.line, l.col
	l.pos += size
	l.col += size
	l.tokens = append(l.tokens, Token{Kind: kind, Text: text, Line: line, Col: col, Start: start, End: l.pos})
}

func (l *Lexer) advanceByte() {
	if l.pos >= len(l.src) {
		return
	}
	if l.src[l.pos] == '\n' {
		l.line++
		l.col = 1
	} else {
		l.col++
	}
	l.pos++
}

func (l *Lexer) peekByte(off int) byte {
	if l.pos+off >= len(l.src) {
		return 0
	}
	return l.src[l.pos+off]
}

func isDigit(b byte) bool { return b >= '0' && b <= '9' }

func isIdentStart(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_'
}
