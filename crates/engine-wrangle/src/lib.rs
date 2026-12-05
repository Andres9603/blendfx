//! Primer subconjunto de suax: operaciones acotadas sobre el atributo de posición.
use logos::Logos;
use std::fmt::Write;

pub const MAX_BYTES: usize = 4096;
const MAX_STATEMENTS: usize = 64;

#[derive(Logos, Debug, PartialEq, Copy, Clone)]
#[logos(skip r"[ \t\r]+|//[^\n]*")]
enum Token {
    #[token("pt")]
    Pt,
    #[token(".")]
    Dot,
    #[token("pos")]
    Pos,
    #[token("vec3")]
    Vector,
    #[token("(")]
    Open,
    #[token(")")]
    Close,
    #[token(",")]
    Comma,
    #[token("+=")]
    Add,
    #[token("-=")]
    Sub,
    #[token("=")]
    Set,
    #[token("-")]
    Minus,
    #[regex(r"[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?")]
    Number,
    #[token("\n")]
    Newline,
    #[token(";")]
    Semi,
}

#[derive(Debug, thiserror::Error)]
#[error("suax, línea {line}: {message}")]
pub struct Diagnostic {
    pub line: usize,
    pub message: &'static str,
}

struct Parser<'a> {
    lexer: logos::Lexer<'a, Token>,
    token: Option<Result<Token, ()>>,
    line: usize,
}

impl Parser<'_> {
    fn error(&self, message: &'static str) -> Diagnostic {
        Diagnostic {
            line: self.line,
            message,
        }
    }

    fn advance(&mut self) {
        if self.token == Some(Ok(Token::Newline)) {
            self.line += 1;
        }
        self.token = self.lexer.next();
    }

    fn take(&mut self, token: Token) -> bool {
        if self.token != Some(Ok(token)) {
            return false;
        }
        self.advance();
        true
    }

    fn expect(&mut self, token: Token, message: &'static str) -> Result<(), Diagnostic> {
        if self.take(token) {
            Ok(())
        } else {
            Err(self.error(message))
        }
    }

    fn component(&mut self) -> Result<f32, Diagnostic> {
        let negative = self.take(Token::Minus);
        if self.token != Some(Ok(Token::Number)) {
            return Err(self.error("se esperaba un número"));
        }
        let value = self
            .lexer
            .slice()
            .parse::<f32>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or_else(|| self.error("el literal excede el rango de float"))?;
        self.advance();
        Ok(if negative { -value } else { value })
    }
}

pub struct Kernel {
    pub wgsl: String,
    /// (línea WGSL, línea suax), numeradas desde uno.
    pub source_map: Vec<(usize, usize)>,
}

impl Kernel {
    /// Diagnóstico lento solo tras un fallo de validación de wgpu.
    pub fn validation_diagnostic(&self) -> Option<String> {
        let (location, message) = match naga::front::wgsl::parse_str(&self.wgsl) {
            Err(err) => (err.location(&self.wgsl), err.to_string()),
            Ok(module) => {
                let err = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::empty(),
                )
                .validate(&module)
                .err()?;
                (err.location(&self.wgsl), err.to_string())
            }
        };
        let generated = location?.line_number as usize;
        let (_, original) = self
            .source_map
            .iter()
            .find(|(wgsl, _)| *wgsl == generated)?;
        Some(format!("suax, línea {original}: {message}"))
    }
}

pub fn compile(source: &str) -> Result<Kernel, Diagnostic> {
    if source.len() > MAX_BYTES {
        return Err(Diagnostic {
            line: 1,
            message: "máximo 4096 bytes por kernel",
        });
    }
    let mut p = Parser {
        lexer: Token::lexer(source),
        token: None,
        line: 1,
    };
    p.advance();
    let header = include_str!("kernel.wgsl");
    let mut wgsl = String::from(header);
    let first_line = header.lines().count() + 1;
    let mut source_map = Vec::new();
    loop {
        while p.take(Token::Newline) || p.take(Token::Semi) {}
        if p.token.is_none() {
            break;
        }
        let line = p.line;
        if source_map.len() == MAX_STATEMENTS {
            return Err(p.error("máximo 64 sentencias"));
        }
        p.expect(Token::Pt, "se esperaba pt.pos")?;
        p.expect(Token::Dot, "se esperaba pt.pos")?;
        p.expect(Token::Pos, "solo se admite el atributo pos")?;
        let op = match p.token {
            Some(Ok(Token::Add)) => "+=",
            Some(Ok(Token::Sub)) => "-=",
            Some(Ok(Token::Set)) => "=",
            _ => return Err(p.error("se esperaba =, += o -=")),
        };
        p.advance();
        p.expect(Token::Vector, "se esperaba vec3")?;
        p.expect(Token::Open, "se esperaba (")?;
        let x = p.component()?;
        let (y, z) = if p.take(Token::Comma) {
            let y = p.component()?;
            p.expect(Token::Comma, "vec3 necesita uno o tres componentes")?;
            (y, p.component()?)
        } else {
            (x, x)
        };
        p.expect(Token::Close, "se esperaba )")?;
        if !matches!(p.token, None | Some(Ok(Token::Newline | Token::Semi))) {
            return Err(p.error("se esperaba fin de sentencia"));
        }
        source_map.push((first_line + source_map.len(), line));
        writeln!(wgsl, "    pos {op} vec3<f32>({x:?}, {y:?}, {z:?});").unwrap();
    }
    if source_map.is_empty() {
        return Err(p.error("kernel vacío"));
    }
    wgsl.push_str("    attr_pos[gid.x] = vec4<f32>(pos, packed.w);\n}\n");
    Ok(Kernel { wgsl, source_map })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kernel_validates_and_maps_lines() {
        let k = compile("// inicio\npt.pos = vec3(2); pt.pos -= vec3(-1, 0.5, 1e-3)\n").unwrap();
        let module = naga::front::wgsl::parse_str(&k.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        for (generated, original) in k.source_map {
            assert_eq!(original, 2);
            assert!(
                k.wgsl
                    .lines()
                    .nth(generated - 1)
                    .unwrap()
                    .contains("vec3<f32>")
            );
        }
    }
    #[test]
    fn rejects_unsupported_and_excessive_work() {
        for s in [
            "",
            "pt.id = vec3(0)",
            "pt.pos += vec3(1,2)",
            "pt.pos += vec3(1e999)",
            "pt.pos += vec3(0) }",
            "for true {}",
        ] {
            assert!(compile(s).is_err(), "{s}");
        }
        assert_eq!(compile("\n\nerror").err().unwrap().line, 3);
        assert!(compile(&"pt.pos += vec3(1)\n".repeat(65)).is_err());
        assert!(compile(&" ".repeat(MAX_BYTES + 1)).is_err());
    }
}
