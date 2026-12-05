//! Primer subconjunto de suax: operaciones acotadas sobre el atributo de posición.
use logos::Logos;
use std::fmt::Write;

pub const MAX_BYTES: usize = 4096;
pub const MAX_PARAMS: usize = 16;
const MAX_STATEMENTS: usize = 64;
const MAX_EXPRESSION_DEPTH: usize = 16;
const MAX_OPERATORS: usize = 64;
const MAX_SIMPLEX_CALLS: usize = 8;

#[derive(Logos, Debug, PartialEq, Copy, Clone)]
#[logos(skip r"[ \t\r]+|//[^\n]*")]
enum Token {
    #[token("param")]
    Param,
    #[token("float")]
    Float,
    #[token("[")]
    LeftBracket,
    #[token("]")]
    RightBracket,
    #[token("..")]
    Range,
    #[token("+")]
    Plus,
    #[token("/")]
    Slash,
    #[token("*")]
    Star,
    #[regex(r"[a-zA-Z_][a-zA-Z_0-9]*")]
    Ident,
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
    simplex_calls: usize,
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

    fn number(&mut self) -> Result<f32, Diagnostic> {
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

    fn parameter(&mut self, params: &[Parameter]) -> Result<Parameter, Diagnostic> {
        if params.len() == MAX_PARAMS {
            return Err(self.error("máximo 16 parámetros"));
        }
        if self.token != Some(Ok(Token::Ident)) {
            return Err(self.error("se esperaba el nombre del parámetro"));
        }
        let name = self.lexer.slice().to_owned();
        if params.iter().any(|p| p.name == name) {
            return Err(self.error("nombre de parámetro duplicado"));
        }
        self.advance();
        self.expect(Token::Float, "se esperaba float")?;
        self.expect(Token::Set, "se esperaba =")?;
        let default = self.number()?;
        let range = if self.take(Token::LeftBracket) {
            let min = self.number()?;
            self.expect(Token::Range, "se esperaba ..")?;
            let max = self.number()?;
            self.expect(Token::RightBracket, "se esperaba ]")?;
            if min > max || default < min || default > max {
                return Err(self.error("rango inválido o valor por defecto fuera del rango"));
            }
            Some((min, max))
        } else {
            None
        };
        Ok(Parameter {
            name,
            default,
            range,
            offset: params.len() * size_of::<f32>(),
        })
    }

    // Precedencia ascendente; el lado derecho usa prec + 1 para asociatividad izquierda.
    fn expression(
        &mut self,
        params: &[Parameter],
        reads_params: &mut bool,
        min_prec: u8,
        depth: usize,
        ops: &mut usize,
    ) -> Result<String, Diagnostic> {
        let mut lhs = self.atom(params, reads_params, depth, ops)?;
        loop {
            let (prec, op) = match self.token {
                Some(Ok(Token::Plus)) => (1, "+"),
                Some(Ok(Token::Minus)) => (1, "-"),
                Some(Ok(Token::Star)) => (2, "*"),
                Some(Ok(Token::Slash)) => (2, "/"),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            *ops += 1;
            if *ops > MAX_OPERATORS {
                return Err(self.error("demasiadas operaciones en una expresión"));
            }
            self.advance();
            let rhs = self.expression(params, reads_params, prec + 1, depth, ops)?;
            lhs = format!("({lhs} {op} {rhs})");
        }
        Ok(lhs)
    }

    fn atom(
        &mut self,
        params: &[Parameter],
        reads_params: &mut bool,
        depth: usize,
        ops: &mut usize,
    ) -> Result<String, Diagnostic> {
        if depth >= MAX_EXPRESSION_DEPTH {
            return Err(self.error("expresión demasiado anidada"));
        }
        if self.take(Token::Minus) {
            let arg = self.atom(params, reads_params, depth + 1, ops)?;
            return Ok(format!("(-{arg})"));
        }
        if self.take(Token::Open) {
            let arg = self.expression(params, reads_params, 1, depth + 1, ops)?;
            self.expect(Token::Close, "se esperaba )")?;
            return Ok(arg);
        }
        if self.take(Token::Pt) {
            self.expect(Token::Dot, "se esperaba pt.pos")?;
            self.expect(Token::Pos, "solo se admite pt.pos")?;
            self.expect(Token::Dot, "se esperaba una componente .x, .y o .z")?;
            let axis = self.lexer.slice();
            if self.token != Some(Ok(Token::Ident)) || !matches!(axis, "x" | "y" | "z") {
                return Err(self.error("componente de posición inválida"));
            }
            self.advance();
            return Ok(format!("pos.{axis}"));
        }
        if self.token == Some(Ok(Token::Ident)) {
            let name = self.lexer.slice();
            self.advance();
            if name == "noise" && self.take(Token::Dot) {
                if self.lexer.slice() != "simplex3" || !self.take(Token::Ident) {
                    return Err(self.error("se esperaba noise.simplex3"));
                }
                if self.simplex_calls == MAX_SIMPLEX_CALLS {
                    return Err(self.error("máximo 8 llamadas a noise.simplex3 por kernel"));
                }
                self.simplex_calls += 1;
                self.expect(Token::Open, "se esperaba (")?;
                let mut coord = if self.take(Token::Pt) {
                    self.expect(Token::Dot, "se esperaba pt.pos")?;
                    self.expect(Token::Pos, "se esperaba pt.pos")?;
                    String::from("pos")
                } else {
                    self.vector(|p| p.expression(params, reads_params, 1, depth + 1, ops))?
                };
                if self.take(Token::Star) {
                    let factor = self.atom(params, reads_params, depth + 1, ops)?;
                    coord = format!("({coord} * {factor})");
                }
                self.expect(Token::Close, "noise.simplex3 necesita un solo vec3")?;
                return Ok(format!("suax_simplex3({coord})"));
            }
            if name == "sim" && self.take(Token::Dot) {
                let expression = match self.lexer.slice() {
                    "time" => "sim.time",
                    "dt" => "sim.dt",
                    "frame" => "f32(sim.frame)",
                    "count" => "f32(sim.count)",
                    "index" => "f32(gid.x)",
                    _ => return Err(self.error("variable de simulación desconocida")),
                };
                self.expect(Token::Ident, "se esperaba una variable de simulación")?;
                return Ok(expression.to_owned());
            }
            if name == "math" && self.take(Token::Dot) {
                let func = self.lexer.slice();
                if self.token != Some(Ok(Token::Ident)) || !matches!(func, "sin" | "cos") {
                    return Err(self.error("se esperaba math.sin o math.cos"));
                }
                self.advance();
                self.expect(Token::Open, "se esperaba (")?;
                let arg = self.expression(params, reads_params, 1, depth + 1, ops)?;
                self.expect(Token::Close, "se esperaba un solo argumento y )")?;
                return Ok(format!("{func}({arg})"));
            }
            let slot = params
                .iter()
                .position(|p| p.name == name)
                .ok_or_else(|| self.error("parámetro sin declarar"))?;
            *reads_params = true;
            return Ok(format!("user.p{slot}"));
        }
        if self.token != Some(Ok(Token::Number)) {
            return Err(self.error("se esperaba una expresión float"));
        }
        Ok(format!("{:?}", self.number()?))
    }

    fn vector(
        &mut self,
        mut component: impl FnMut(&mut Self) -> Result<String, Diagnostic>,
    ) -> Result<String, Diagnostic> {
        self.expect(Token::Vector, "se esperaba vec3")?;
        self.expect(Token::Open, "se esperaba (")?;
        let x = component(self)?;
        let vector = if self.take(Token::Comma) {
            let y = component(self)?;
            self.expect(Token::Comma, "vec3 necesita uno o tres componentes")?;
            let z = component(self)?;
            format!("vec3<f32>({x}, {y}, {z})")
        } else {
            format!("vec3<f32>({x})")
        };
        self.expect(Token::Close, "se esperaba )")?;
        Ok(vector)
    }

    fn end_statement(&self) -> Result<(), Diagnostic> {
        if matches!(self.token, None | Some(Ok(Token::Newline | Token::Semi))) {
            Ok(())
        } else {
            Err(self.error("se esperaba fin de sentencia"))
        }
    }
}

pub struct Parameter {
    pub name: String,
    pub default: f32,
    pub range: Option<(f32, f32)>,
    pub offset: usize,
}

impl Parameter {
    pub fn accepts(&self, value: f32) -> bool {
        value.is_finite()
            && self
                .range
                .is_none_or(|(min, max)| (min..=max).contains(&value))
    }
}

pub struct Kernel {
    pub wgsl: String,
    pub parameters: Vec<Parameter>,
    pub reads_params: bool,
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
        simplex_calls: 0,
    };
    p.advance();
    let header = include_str!("kernel.wgsl");
    let mut body = String::new();
    let mut parameters = Vec::new();
    let mut reads_params = false;
    let mut source_map = Vec::new();
    loop {
        while p.take(Token::Newline) || p.take(Token::Semi) {}
        if p.token.is_none() {
            break;
        }
        if p.take(Token::Param) {
            if !source_map.is_empty() {
                return Err(p.error("declara los parámetros antes de las operaciones"));
            }
            parameters.push(p.parameter(&parameters)?);
            p.end_statement()?;
            continue;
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
        let vector = p.vector(|p| p.expression(&parameters, &mut reads_params, 1, 0, &mut 0))?;
        let factor = if p.take(Token::Star) {
            format!(" * {}", p.atom(&parameters, &mut reads_params, 0, &mut 0)?)
        } else {
            String::new()
        };
        p.end_statement()?;
        source_map.push((source_map.len(), line));
        writeln!(body, "    pos {op} {vector}{factor};").unwrap();
    }
    if source_map.is_empty() {
        return Err(p.error("kernel vacío"));
    }
    let mut wgsl = String::new();
    if p.simplex_calls != 0 {
        wgsl.push_str(include_str!("simplex3.wgsl"));
    }
    if reads_params {
        wgsl.push_str("struct UserParams {\n");
        for slot in 0..parameters.len() {
            let align = if slot == 0 { "@align(16) " } else { "" };
            writeln!(wgsl, "    {align}p{slot}: f32,").unwrap();
        }
        wgsl.push_str("}\n@group(0) @binding(1) var<uniform> user: UserParams;\n");
    }
    wgsl.push_str(header);
    let first_line = wgsl.lines().count() + 1;
    for (generated, _) in &mut source_map {
        *generated += first_line;
    }
    wgsl.push_str(&body);
    wgsl.push_str("    attr_pos[gid.x] = vec4<f32>(pos, packed.w);\n}\n");
    Ok(Kernel {
        wgsl,
        source_map,
        parameters,
        reads_params,
    })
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
    fn float_layout_matches_wgsl_and_defaults_do_not_specialize_the_shader() {
        let declarations: String = (0..5)
            .map(|i| format!("param peso{i} float = 1 [-2..3]\n"))
            .collect();
        let script = declarations + "pt.pos += vec3(-peso0, peso2, peso4) * peso3";
        let k = compile(&script).unwrap();
        assert!(k.reads_params);
        assert_eq!(
            k.parameters.iter().map(|p| p.offset).collect::<Vec<_>>(),
            [0, 4, 8, 12, 16]
        );
        let module = naga::front::wgsl::parse_str(&k.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        let ty = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("UserParams"))
            .unwrap()
            .1;
        match &ty.inner {
            naga::TypeInner::Struct { members, span } => {
                assert_eq!(*span, 32);
                for (m, p) in members.iter().zip(&k.parameters) {
                    assert_eq!(m.offset as usize, p.offset);
                }
            }
            _ => panic!("UserParams debe ser un struct"),
        }
        assert_eq!(k.source_map[0].1, 6);
        assert_eq!(
            k.wgsl,
            compile(&script.replace("= 1", "= -2")).unwrap().wgsl
        );
        let unused = compile("param peso float = 4; pt.pos = vec3(0)").unwrap();
        assert!(!unused.reads_params && !unused.wgsl.contains("UserParams"));
    }

    #[test]
    fn rejects_invalid_parameter_declarations_and_references() {
        for src in [
            "param v float = 9 [1..3]",
            "param v float = 1 [2..0]",
            "param v float = 1e999",
            "param v float = 0; param v float = 1",
            "param v int = 2",
            "param v float = 1 [0.1.2]",
        ] {
            assert!(
                compile(&format!("{src}\npt.pos = vec3(0)")).is_err(),
                "{src}"
            );
        }
        assert!(compile("pt.pos = vec3(missing)").is_err());
        let many: String = (0..=MAX_PARAMS)
            .map(|i| format!("param p{i} float = 0\n"))
            .collect();
        assert!(compile(&(many + "pt.pos = vec3(0)")).is_err());
    }

    #[test]
    fn simulation_globals_are_read_only_and_validate() {
        let source = "param sim float = 2\npt.pos = vec3(sim.time * sim, sim.dt, sim.frame)\npt.pos += vec3(sim.index / sim.count)";
        let kernel = compile(source).unwrap();
        let module = naga::front::wgsl::parse_str(&kernel.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        for invalid in ["sim.frame = 2", "pt.pos = vec3(sim.unknown)"] {
            assert_eq!(
                compile(&format!("// suax\n{invalid}")).err().unwrap().line,
                2
            );
        }
    }

    #[test]
    fn simplex_validates_and_only_links_on_use() {
        let script = "param noise float = 2\npt.pos = vec3(noise.simplex3(pt.pos * noise), noise.simplex3(vec3(0, 0, sim.time)), 0)";
        let kernel = compile(script).unwrap();
        let module = naga::front::wgsl::parse_str(&kernel.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(kernel.wgsl.matches("fn suax_simplex3(").count(), 1);
        let (generated, original) = kernel.source_map[0];
        assert_eq!(original, 2);
        assert!(
            kernel
                .wgsl
                .lines()
                .nth(generated - 1)
                .unwrap()
                .contains("pos = vec3")
        );
        assert!(
            !compile("param noise float = 1\npt.pos = vec3(noise)")
                .unwrap()
                .wgsl
                .contains("simplex")
        );
        for arg in ["0", "pt.pos.x", "pt.pos, pt.pos", "vec3(1,2)", ""] {
            assert_eq!(
                compile(&format!("// ruido\npt.pos = vec3(noise.simplex3({arg}))"))
                    .err()
                    .unwrap()
                    .line,
                2
            );
        }
        let call = "pt.pos += vec3(noise.simplex3(pt.pos))\n";
        assert!(compile(&call.repeat(MAX_SIMPLEX_CALLS)).is_ok());
        assert_eq!(
            compile(&call.repeat(MAX_SIMPLEX_CALLS + 1))
                .err()
                .unwrap()
                .line,
            MAX_SIMPLEX_CALLS + 1
        );
    }

    #[test]
    fn trig_and_precedence() {
        let k = compile("param math float = 3\npt.pos = vec3(math.sin(pt.pos.x * math + 1), math.cos(0), 8 / 4 / 2) * (2 - 1)").unwrap();
        assert!(k.wgsl.contains("sin(((pos.x * user.p0) + 1.0))"));
        assert!(k.wgsl.contains("((8.0 / 4.0) / 2.0)"));
        let module = naga::front::wgsl::parse_str(&k.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        for expr in ["math.pow(2)", "math.sin(1,2)", "math.cos()", "1 +"] {
            assert_eq!(
                compile(&format!("// prueba\npt.pos = vec3({expr})"))
                    .err()
                    .unwrap()
                    .line,
                2
            );
        }
        assert!(
            compile(&format!(
                "pt.pos = vec3({}0{})",
                "(".repeat(32),
                ")".repeat(32)
            ))
            .is_err()
        );
        assert!(compile(&format!("pt.pos = vec3(0{})", " + 1".repeat(65))).is_err());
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
