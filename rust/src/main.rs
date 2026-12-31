//! Read raw, interleaved 256×256 RGB8 images from standard input.
use galaxy_hl::{Engine, IMAGE_BYTES, View, average};
use std::{
    io::{self, Read, Write},
    time::Instant,
};
fn main() -> io::Result<()> {
    let flags: Vec<_> = std::env::args().skip(1).collect();
    if flags.iter().any(|s| {
        !matches!(
            s.as_str(),
            "--features" | "--serial" | "--check" | "--refit" | "--help"
        )
    }) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unknown flag, see --help",
        ));
    }
    if flags.iter().any(|s| s == "--help") {
        println!("galaxy-hl [--serial] [--features] < input.rgb
Read 256 x 256 RGB8 frames. Write JSON lines. --features adds 256 mean scaled coordinates and the measured geometry for each view. --check and --refit are for the agreement test.");
        return Ok(());
    }
    let features = flags.iter().any(|s| s == "--features");
    let check = std::env::args().any(|s| s == "--check");
    let serial = std::env::args().any(|s| s == "--serial");
    let refit = check && std::env::args().any(|s| s == "--refit");
    let mut training = vec![];
    let start = Instant::now();
    let mut engine = Engine::default();
    eprintln!(
        "initialization {:.3} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    let mut stdin = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut input = vec![0u8; IMAGE_BYTES];
    let mut times = vec![];
    let mut count = 0usize;
    let mut elapsed = 0.;
    loop {
        if stdin.read(&mut input[..1])? == 0 {
            break;
        }
        stdin.read_exact(&mut input[1..])?;
        let start = Instant::now();
        let vs: [View; 3] = if serial {
            std::array::from_fn(|i| engine.view(&input, i))
        } else {
            engine.parallel_views(&input)
        };
        let d = average(&vs);
        if refit && training.len() < 32 {
            training.push(d.clone());
            if training.len() == 32 {
                engine.classifier =
                    galaxy_hl::Classifier::fit(&training, &galaxy_hl::default_labels().1)
            }
        }
        let p = engine.classifier.predict(&d);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        count += 1;
        elapsed += ms;
        if check {
            times.push(ms);
        }
        if check {
            for v in vs {
                for x in &v.raw {
                    out.write_all(&x.to_le_bytes())?
                }
                for x in v.descriptor.z.iter().chain(&v.descriptor.votes) {
                    out.write_all(&x.to_le_bytes())?
                }
            }
            for x in p.probabilities {
                out.write_all(&x.to_le_bytes())?
            }
        } else if features {
            writeln!(
                out,
                "{{\"features\":{:?},\"geometry\":{:?},\"votes\":{:?},\"questions\":{:?},\"classes\":{:?}}}",
                d.z,
                vs.each_ref().map(|v| v.maps.geometry),
                d.votes,
                p.questions,
                p.probabilities
            )?;
            out.flush()?;
        } else {
            writeln!(
                out,
                "{{\"votes\":{:?},\"questions\":{:?},\"classes\":{:?}}}",
                d.votes, p.questions, p.probabilities
            )?;
            out.flush()?
        }
    }
    if check {
        eprintln!("{:?}", times)
    } else if count > 0 {
        eprintln!(
            "{} images, mean {:.3} ms/image",
            count,
            elapsed / count as f64
        )
    }
    Ok(())
}
