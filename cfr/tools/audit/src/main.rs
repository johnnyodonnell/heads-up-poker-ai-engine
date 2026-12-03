//! Fold audit: how the served table (v1c) answers aggression, exactly.
//!
//! For each line, the bot's range at its decision is the product of its own
//! table probabilities along the line (Engine::table_likelihood, the same
//! code live solving uses); its response is Engine::table_play_all (the same
//! path `decide` takes: translation, fallback, action mapping). Off-menu
//! sizes are translated per hand seed, so results are averaged over seeds and
//! split by what the human's last action was translated to.
//!
//!   audit --run v1c [--stack 200] [--boards 200] [--seeds 32] [--only NAME]

use std::collections::BTreeMap;
use std::path::PathBuf;

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

use hu_cfr::engine::Engine;
use hu_cfr::live::showdown::{holes, H};
use hu_cfr::strategy::StrategyMeta;
use hu_core::cards::Card;
use hu_core::rules::{Action, ActionType, Phase, State};

fn hu_home() -> PathBuf {
    std::env::var("HU_HOME").expect("HU_HOME").into()
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn load_engine(run: &str) -> Engine {
    let root = hu_home().join("strategies").join(run);
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("meta.json").exists() && p.join("probs.u8").exists())
        .collect();
    dirs.sort();
    let meta: StrategyMeta = serde_json::from_str(&std::fs::read_to_string(dirs[0].join("meta.json")).unwrap()).unwrap();
    Engine::load(&hu_home().join("data").join(&meta.abstraction), &dirs).expect("load engine")
}

#[derive(Clone, Copy, Debug)]
enum Pick {
    Passive,
    To(i32),
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Hum(Action),
    Bot(Pick),
}

fn hum_to(x: i32) -> Step {
    Step::Hum(Action::to(ActionType::Raise, x))
}
fn hum_bet(x: i32) -> Step {
    Step::Hum(Action::to(ActionType::Bet, x))
}
fn hum_call() -> Step {
    Step::Hum(Action::new(ActionType::Call))
}
fn hum_check() -> Step {
    Step::Hum(Action::new(ActionType::Check))
}
fn hum_allin() -> Step {
    Step::Hum(Action::new(ActionType::AllIn))
}
fn bot_passive() -> Step {
    Step::Bot(Pick::Passive)
}
fn bot_to(x: i32) -> Step {
    Step::Bot(Pick::To(x))
}

/// Deck so start_hand deals seat 0 `h0`, seat 1 `h1`, then `board` (5 cards).
fn deck(h0: [Card; 2], h1: [Card; 2], board: &[Card]) -> Vec<Card> {
    let mut used = [false; 52];
    for &c in h0.iter().chain(h1.iter()).chain(board.iter()) {
        assert!(!used[c as usize]);
        used[c as usize] = true;
    }
    let mut order = vec![h0[0], h0[1], h1[0], h1[1]];
    order.extend_from_slice(board);
    order.extend((0..52u8).filter(|&c| !used[c as usize]));
    order.reverse();
    order
}

fn live_w(board: &[Card]) -> Vec<f64> {
    holes().iter().map(|&[a, b]| if board.contains(&a) || board.contains(&b) { 0.0 } else { 1.0 }).collect()
}

/// Bot is seat 0, human seat 1. `button` 0 = bot is SB/button.
struct Spot {
    init: State,
    s: State,
    hole_bot: [Card; 2],
}

fn build(e: &Engine, stacks: [i32; 2], button: usize, board: &[Card], steps: &[Step], seed: u64) -> Result<Spot, String> {
    let spare: Vec<Card> = (0..52u8).filter(|c| !board.contains(c)).collect();
    let (hb, hh) = ([spare[0], spare[1]], [spare[2], spare[3]]);
    let mut s = State::new_table(stacks);
    s.button = (1 - button) as i32;
    s.start_hand(deck(hb, hh, board));
    if s.button as usize != button {
        return Err("button".into());
    }
    let init = s.clone();
    for (i, st) in steps.iter().enumerate() {
        while s.phase == Phase::StreetComplete {
            s.advance_street();
        }
        if s.phase != Phase::Betting {
            return Err(format!("step {i}: hand over"));
        }
        let seat = s.to_act as usize;
        match *st {
            Step::Hum(a) => {
                if seat != 1 {
                    return Err(format!("step {i}: not the human's turn"));
                }
                let l = s.legal().unwrap();
                if matches!(a.kind, ActionType::Bet | ActionType::Raise) {
                    let x = a.amount.unwrap();
                    if x < l.min_raise_to || x > l.max_raise_to {
                        return Err(format!("step {i}: human raise to {x} not legal ({}..{})", l.min_raise_to, l.max_raise_to));
                    }
                }
                s.apply(a);
            }
            Step::Bot(p) => {
                if seat != 0 {
                    return Err(format!("step {i}: not the bot's turn"));
                }
                let w = live_w(&s.community);
                let (opts, _) = e.table_play_all(&s, stacks, button, seed, &w);
                let a = opts
                    .iter()
                    .copied()
                    .find(|a| match p {
                        Pick::Passive => matches!(a.kind, ActionType::Check | ActionType::Call),
                        Pick::To(x) => matches!(a.kind, ActionType::Bet | ActionType::Raise) && a.amount == Some(x),
                    })
                    .ok_or_else(|| format!("step {i}: bot option {p:?} not in {opts:?}"))?;
                s.apply(a);
            }
        }
    }
    while s.phase == Phase::StreetComplete {
        s.advance_street();
    }
    if s.phase != Phase::Betting || s.to_act != 0 {
        return Err("not the bot's decision at the end".into());
    }
    Ok(Spot { init, s, hole_bot: hb })
}

#[derive(Default, Clone)]
struct Acc {
    mass: f64,
    fold: f64,
    pass: f64,
    agg: f64,
    allin: f64,
    uniform: f64,
    fallback: f64,
    /// translated-to label -> (mass, fold mass)
    maps: BTreeMap<String, (f64, f64)>,
}

impl Acc {
    fn add(&mut self, o: &Acc) {
        self.mass += o.mass;
        self.fold += o.fold;
        self.pass += o.pass;
        self.agg += o.agg;
        self.allin += o.allin;
        self.uniform += o.uniform;
        self.fallback += o.fallback;
        for (k, v) in &o.maps {
            let m = self.maps.entry(k.clone()).or_default();
            m.0 += v.0;
            m.1 += v.1;
        }
    }
}

/// The bot's response at the end of `steps`, range-weighted.
fn respond(e: &Engine, stacks: [i32; 2], button: usize, board: &[Card], steps: &[Step], seed: u64) -> Result<Acc, String> {
    let sp = build(e, stacks, button, board, steps, seed)?;
    let s = &sp.s;
    let dead = s.community.clone();
    let mut w = e
        .table_likelihood(&sp.init, &s.actions, 0, stacks, button, seed, &dead)
        .ok_or("a bot action is not one its table takes")?;
    for (h, &[a, b]) in holes().iter().enumerate() {
        if dead.contains(&a) || dead.contains(&b) {
            w[h] = 0.0;
        }
    }
    let (opts, p) = e.table_play_all(s, stacks, button, seed, &w);
    let tp = e.table_play(s, sp.hole_bot, stacks, button, seed)?;
    let label = tp.debug.path.last().cloned().unwrap_or_default().replace("you: ", "");
    let mut acc = Acc::default();
    let strat = e.pick(stacks[0].min(stacks[1]));
    let mut q = [0f64; 16];
    for h in 0..H {
        if w[h] == 0.0 {
            continue;
        }
        acc.mass += w[h];
        for (o, a) in opts.iter().enumerate() {
            let x = p[o * H + h] * w[h];
            match a.kind {
                ActionType::Fold => acc.fold += x,
                ActionType::Check | ActionType::Call => acc.pass += x,
                ActionType::AllIn => {
                    acc.agg += x;
                    acc.allin += x
                }
                _ => acc.agg += x,
            }
        }
        if let Some(node) = tp.debug.node {
            let n = strat.tree.nodes[node as usize].n as usize;
            let b = e.abs.bucket(s.street.index(), holes()[h], &s.community);
            strat.probs(node, b, &mut q[..n]);
            if q[..n].iter().all(|&x| (x - 1.0 / n as f64).abs() < 0.02) {
                acc.uniform += w[h];
            }
        }
    }
    if tp.debug.fallback.is_some() {
        acc.fallback = acc.mass;
    }
    let key = if let Some(f) = &tp.debug.fallback { format!("FALLBACK ({f})") } else { label };
    acc.maps.insert(key, (acc.mass, acc.fold));
    Ok(acc)
}

fn pct(x: f64, m: f64) -> String {
    if m <= 0.0 {
        "   -".into()
    } else {
        format!("{:4.0}%", 100.0 * x / m)
    }
}

/// One table row: the human's final action described by `what`, break-even
/// fold rate `be` for a pure bluff of that size.
fn row(what: &str, be: f64, a: &Acc) {
    let maps: Vec<String> = a
        .maps
        .iter()
        .map(|(k, v)| format!("{} {}→fold {}", pct(v.0, a.mass).trim(), k, pct(v.1, v.0).trim()))
        .collect();
    let flag = if a.mass > 0.0 && a.fold / a.mass > be + 0.005 { " <-- folds more than break-even" } else { "" };
    println!(
        "  {what:<26} BE {:>4.0}% | fold {} call {} raise {} (all-in {}) | untrained {} fallback {}{flag}",
        be * 100.0,
        pct(a.fold, a.mass),
        pct(a.pass, a.mass),
        pct(a.agg, a.mass),
        pct(a.allin, a.mass),
        pct(a.uniform, a.mass),
        pct(a.fallback, a.mass),
    );
    println!("      translated: {}", maps.join(" | "));
}

fn run_pre(e: &Engine, stacks: [i32; 2], button: usize, steps: &[Step], seeds: u64) -> Acc {
    let board: Vec<Card> = vec![0, 1, 2, 3, 4];
    let parts: Vec<Acc> = (1..=seeds)
        .into_par_iter()
        .map(|sd| respond(e, stacks, button, &board, steps, sd * 0x9E37_79B9).unwrap_or_else(|err| panic!("{err}")))
        .collect();
    let mut acc = Acc::default();
    for p in &parts {
        acc.add(p);
    }
    acc
}

fn run_post(e: &Engine, stacks: [i32; 2], button: usize, boards: &[Vec<Card>], steps: &(dyn Fn(&[Card]) -> Option<Vec<Step>> + Sync), seeds: u64) -> Acc {
    let parts: Vec<Acc> = boards
        .par_iter()
        .flat_map_iter(|b| {
            (1..=seeds).filter_map(move |sd| {
                let st = steps(b)?;
                match respond(e, stacks, button, b, &st, sd * 0x9E37_79B9) {
                    Ok(a) => Some(a),
                    Err(err) => {
                        eprintln!("skip board: {err}");
                        None
                    }
                }
            })
        })
        .collect();
    let mut acc = Acc::default();
    for p in &parts {
        acc.add(p);
    }
    acc
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let run = flag(&args, "--run").unwrap_or("v1c".into());
    let stack: i32 = flag(&args, "--stack").map(|x| x.parse().unwrap()).unwrap_or(200);
    let nboards: usize = flag(&args, "--boards").map(|x| x.parse().unwrap()).unwrap_or(200);
    let seeds: u64 = flag(&args, "--seeds").map(|x| x.parse().unwrap()).unwrap_or(32);
    let only = flag(&args, "--only");
    let want = |n: &str| only.as_deref().map_or(true, |o| o.split(',').any(|x| x == n));
    let t = std::time::Instant::now();
    let mut e = load_engine(&run);
    if let Some(f) = flag(&args, "--fallback") {
        e.fallback = hu_cfr::engine::Fallback::parse(&f).expect("--fallback equity|range");
    }
    eprintln!("fallback: {}", e.fallback.name());
    let stacks = [stack, stack];
    eprintln!("loaded {run} in {:.1}s; stack {stack} chips ({}bb), strategy {}bb", t.elapsed().as_secs_f64(), stack / 2, e.pick(stack).meta.stack / 2);
    let mut rng = SmallRng::seed_from_u64(7);
    let boards: Vec<Vec<Card>> = (0..nboards)
        .map(|_| {
            let mut d: Vec<Card> = (0..52).collect();
            d.shuffle(&mut rng);
            d[..5].to_vec()
        })
        .collect();

    // Bot SB root: what it does first.
    if want("root") {
        let s = build(&e, stacks, 0, &[0, 1, 2, 3, 4], &[], 1).unwrap().s;
        let w = live_w(&[]);
        let (opts, p) = e.table_play_all(&s, stacks, 0, 1, &w);
        let tot: f64 = w.iter().sum();
        println!("\n== Bot on the button, first action (share of all 1,326 hands)");
        for (o, a) in opts.iter().enumerate() {
            let m: f64 = (0..H).map(|h| p[o * H + h] * w[h]).sum();
            println!("  {:<14} {}", format!("{:?} {:?}", a.kind, a.amount.unwrap_or(0)), pct(m, tot));
        }
    }

    if want("bbopen") {
        println!("\n== Bot in the big blind, you open to X (BE = fold rate that makes an any-two open profitable at once)");
        for x in [4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 30, 50] {
            let a = run_pre(&e, stacks, 1, &[hum_to(x)], seeds * 4);
            row(&format!("open to {x} ({}bb)", x as f64 / 2.0), (x - 1) as f64 / (x + 2) as f64, &a);
        }
        let a = run_pre(&e, stacks, 1, &[hum_allin()], seeds * 4);
        row("open all-in", (stack - 1) as f64 / (stack + 2) as f64, &a);
    }

    if want("sb3bet") {
        for o in [4, 5, 6] {
            println!("\n== Bot opens to {o} on the button, you 3-bet to X");
            let mut xs: Vec<i32> = [2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 12.0].iter().map(|m| (o as f64 * m).round() as i32).collect();
            xs.dedup();
            for x in xs {
                if x >= stack {
                    continue;
                }
                let a = run_pre(&e, stacks, 0, &[bot_to(o), hum_to(x)], seeds * 4);
                row(&format!("3-bet to {x} ({:.1}x)", x as f64 / o as f64), (x - 2) as f64 / (x + o) as f64, &a);
            }
            let a = run_pre(&e, stacks, 0, &[bot_to(o), hum_allin()], seeds * 4);
            row("3-bet all-in", (stack - 2) as f64 / (stack + o) as f64, &a);
        }
    }

    if want("sblimp") {
        println!("\n== Bot limps on the button, you raise to X");
        for x in [4, 6, 8, 10, 12, 16, 20, 30] {
            let a = run_pre(&e, stacks, 0, &[bot_passive(), hum_to(x)], seeds * 4);
            row(&format!("raise to {x}"), (x - 2) as f64 / (x + 2) as f64, &a);
        }
    }

    if want("bb4bet") {
        // Bot's 3-bet sizes vs a 2.5bb open: the table's menu.
        let s = build(&e, stacks, 1, &[0, 1, 2, 3, 4], &[hum_to(5)], 1).unwrap().s;
        let (opts, _) = e.table_play_all(&s, stacks, 1, 1, &live_w(&[]));
        let threes: Vec<i32> = opts.iter().filter(|a| a.kind == ActionType::Raise).filter_map(|a| a.amount).collect();
        for t3 in threes {
            println!("\n== You open to 5, bot 3-bets to {t3}, you 4-bet to Y");
            for m in [2.0, 2.2, 2.5, 3.0, 4.0] {
                let y = (t3 as f64 * m).round() as i32;
                if y >= stack {
                    continue;
                }
                let a = run_pre(&e, stacks, 1, &[hum_to(5), bot_to(t3), hum_to(y)], seeds * 4);
                row(&format!("4-bet to {y} ({m:.1}x)"), (y - 5) as f64 / (y + t3) as f64, &a);
            }
            let a = run_pre(&e, stacks, 1, &[hum_to(5), bot_to(t3), hum_allin()], seeds * 4);
            row("4-bet all-in", (stack - 5) as f64 / (stack + t3) as f64, &a);
        }
    }

    if want("sb5bet") {
        let s = build(&e, stacks, 0, &[0, 1, 2, 3, 4], &[bot_to(4), hum_to(12)], 1).unwrap().s;
        let (opts, _) = e.table_play_all(&s, stacks, 0, 1, &live_w(&[]));
        println!("\n== Bot opens to 4, you 3-bet to 12: bot's options {:?}", opts);
        let fours: Vec<i32> = opts.iter().filter(|a| a.kind == ActionType::Raise).filter_map(|a| a.amount).collect();
        for f4 in fours {
            println!("\n== Bot opens to 4, you 3-bet to 12, bot 4-bets to {f4}, you 5-bet to Z");
            for m in [2.0, 2.5, 3.0] {
                let z = (f4 as f64 * m).round() as i32;
                if z >= stack {
                    continue;
                }
                let a = run_pre(&e, stacks, 0, &[bot_to(4), hum_to(12), bot_to(f4), hum_to(z)], seeds * 4);
                row(&format!("5-bet to {z} ({m:.1}x)"), (z - 12) as f64 / (z + f4) as f64, &a);
            }
            let a = run_pre(&e, stacks, 0, &[bot_to(4), hum_to(12), bot_to(f4), hum_allin()], seeds * 4);
            row("5-bet all-in", (stack - 12) as f64 / (stack + f4) as f64, &a);
        }
    }

    if want("flopcbet") {
        println!("\n== You open to 5, bot calls in the big blind, checks the flop; you bet B into 10 ({} flops)", boards.len());
        for b in [3, 4, 5, 7, 8, 10, 13, 15, 20, 25, 30, 50] {
            let a = run_post(&e, stacks, 1, &boards, &|_bd| Some(vec![hum_to(5), bot_passive(), bot_passive(), hum_bet(b)]), seeds);
            row(&format!("bet {b} ({:.2} pot)", b as f64 / 10.0), b as f64 / (b + 10) as f64, &a);
        }
        let a = run_post(&e, stacks, 1, &boards, &|_bd| Some(vec![hum_to(5), bot_passive(), bot_passive(), hum_allin()]), seeds);
        row("bet all-in", (stack - 5) as f64 / (stack - 5 + 10) as f64, &a);
    }

    if want("flopxr") {
        println!("\n== Bot opens to 4, you call, check the flop, bot bets 3 into 8, you raise to R ({} flops)", boards.len());
        for r in [6, 8, 10, 12, 15, 20, 25, 35, 50, 75] {
            let a = run_post(&e, stacks, 0, &boards, &|_bd| Some(vec![bot_to(4), hum_call(), hum_check(), bot_to(3), hum_to(r)]), seeds);
            row(&format!("raise to {r}"), r as f64 / (r + 8 + 3) as f64, &a);
        }
        let a = run_post(&e, stacks, 0, &boards, &|_bd| Some(vec![bot_to(4), hum_call(), hum_check(), bot_to(3), hum_allin()]), seeds);
        row("raise all-in", (stack - 4) as f64 / (stack - 4 + 11) as f64, &a);
    }

    if want("turnbarrel") {
        println!("\n== You open to 5, bot calls; flop: bot checks, you bet 7, bot calls; turn: bot checks, you bet B into 24 ({} boards)", boards.len());
        for b in [8, 12, 16, 18, 24, 30, 36, 48, 72] {
            let a = run_post(&e, stacks, 1, &boards, &|_bd| Some(vec![hum_to(5), bot_passive(), bot_passive(), hum_bet(7), bot_passive(), bot_passive(), hum_bet(b)]), seeds);
            row(&format!("bet {b} ({:.2} pot)", b as f64 / 24.0), b as f64 / (b + 24) as f64, &a);
        }
        let a = run_post(&e, stacks, 1, &boards, &|_bd| Some(vec![hum_to(5), bot_passive(), bot_passive(), hum_bet(7), bot_passive(), bot_passive(), hum_allin()]), seeds);
        row("bet all-in", (stack - 12) as f64 / (stack - 12 + 24) as f64, &a);
    }
    eprintln!("done in {:.1}s", t.elapsed().as_secs_f64());
}
