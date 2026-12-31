use std::process::ExitCode;

fn main() -> ExitCode {
    match scion::cli::run(std::env::args_os().skip(1)) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("scion: {err}");
            ExitCode::FAILURE
        }
    }
}
