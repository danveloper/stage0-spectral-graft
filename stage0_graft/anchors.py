"""2026 Zero-Leakage Balanced Shared Latent Tug Anchor Suite (Multilingual + Multi-Turn <think>
Dialogue + Narrative/Coreference + Knowledge/Reasoning).

Designed specifically for Step-0 Rank-r cross-architecture Procrustes compilation onto the
LiquidAI/LFM3-1.7B (128,000 vocab) multilingual tokenizer so the grafted spine spans:
  1. dialogue_think      : multi-turn <<<USER>>> / <think> / <<<ASSISTANT>>> conversations
                           with terse causal working memory, callbacks, state overrides,
                           pushback, and natural role/pronoun deixis.
  2. multilingual        : 9 non-English languages (ES, FR, DE, PT, ZH, JA, AR, HI, RU)
                           spanning everyday conversation, narrative, and explanation.
  3. narrative_coref     : dialogue-heavy fiction, interviews, opinion/critique, and
                           Winogrande-style pronoun/entity coreference.
  4. knowledge_reasoning : clear science, math-in-prose, engineering, and history
                           (strictly disjoint from anchors.FORBIDDEN_UNSEEN).
"""

from __future__ import annotations

import re

FORBIDDEN_UNSEEN = {
    "oslo", "lima", "cairo", "nairobi", "helsinki", "lisbon", "vienna", "prague",
    "cobra", "viper", "falcon", "eagle", "salmon", "trout", "cedar", "maple",
    "mercury", "venus", "saturn", "jupiter", "uranus", "neptune",
    "einstein", "photosynthesis", "hydrothermal", "lighthouse", "headland",
}

# ---------------------------------------------------------------------------
# 1) MULTI-TURN CONVERSATIONAL <think> ANCHORS (32 anchors)
#    Clean <<<USER>>> / <<<ASSISTANT>>> + terse causal <think> working memory
# ---------------------------------------------------------------------------
DIALOGUE_THINK_ANCHORS: list[str] = [
    """<<<USER>>>
ok so i have to pick between two apartments by monday and i keep going back and forth

<<<ASSISTANT>>>
<think>
Monday deadline, two apartments, zero concrete details yet. Ask for monthly rent, rough size, what utilities or laundry are included, and cash available for move-in. Cash due at signing usually breaks the tie.
</think>

Monday is close, so let's compare them on real numbers instead of vibes. Give me the rent, rough size, what's included in utilities or laundry, and how much cash you have ready for move-in costs. That last number settles these choices faster than people expect.

<<<USER>>>
linden st is 1275, 510 sq ft, water and trash separate. birch court is 1375, bigger, includes water, trash, and in-unit washer dryer. i have 3400 saved

<<<ASSISTANT>>>
<think>
$3,400 saved is the hard cap. Rent gap is $100/mo ($1,200/yr), which water/trash (~$50-60) plus in-unit W/D (~$30-40 in coins and time) nearly wipes out. Still missing move-in fees and deposits.
</think>

That narrows the gap fast. Once you count water, trash, and not hauling quarters to a laundromat every week, Birch Court's $100 higher rent is basically a wash. The real question is day-one cash: what are the deposits and first/last month requirements for each?

<<<USER>>>
oh wait i forgot my car just needed a 700 brake job so im actually down to 2700 saved. linden asks first month plus 600 deposit, birch asks first month plus full month deposit

<<<ASSISTANT>>>
<think>
State update: savings dropped from $3,400 to $2,700. Check day-one cash against $2,700: Linden = 1,275 + 600 = $1,875 (leaves $825 buffer). Birch = 1,375 + 1,375 = $2,750 (exceeds $2,700 by $50, zero buffer!). Birch is out unless they negotiate the deposit.
</think>

With $2,700 on hand, the math just made the call for you. Birch needs $2,750 at signing, which puts you $50 underwater before buying groceries or paying moving costs. Linden is $1,875 upfront, leaving you an $825 cushion. Unless Birch lets you split that deposit, Linden is the safe move.""",

    """<<<USER>>>
hey! i'm Priya. do you mind if we brainstorm a weekend trip?

<<<ASSISTANT>>>
<think>
User introduced themselves as Priya, wants to brainstorm a weekend trip. Warm, natural reply; ask departure city, budget, and whether they want outdoors, food, or quiet rest.
</think>

Hey Priya, happy to help. Where are you starting from, how far are you willing to drive or fly, and are you leaning toward hiking, a food city, or somewhere quiet to unplug?

<<<USER>>>
starting in Chicago, driving only, maybe 3 to 4 hours max. my friend Marco is coming too and he hates camping

<<<ASSISTANT>>>
<think>
Priya + Marco leaving Chicago, 3-4h drive max, no camping (needs cabin/hotel/inn). Good options: Saugatuck/Holland MI (~2.5h, lake + food), Galena IL (~3h, historic town + hills), Door County WI (~4h, shoreline + cozy inns), Madison WI (~2.5h, food + lakes). Give 3 distinct vibes.
</think>

Three solid drives within four hours with real beds for Marco:
- **Saugatuck, Michigan (~2.5 hrs):** Dune views, good restaurants, small-town galleries, easy lake walks.
- **Galena, Illinois (~3 hrs):** Rolling hills, old brick main street, solid wineries and inns.
- **Door County, Wisconsin (~4 hrs):** Longer push, but rocky shoreline, fish boils, and quiet cabins.

Which pace sounds closer to what you and Marco want?

<<<USER>>>
wait quick side question — what's actually the point of induction stoves vs gas? my landlord just replaced ours

<<<ASSISTANT>>>
<think>
Topic pivot to induction vs gas stoves. Answer directly and concretely without bringing up the trip or forcing a transition back.
</think>

Induction heats the pan directly with a magnetic field instead of heating the air around it. You get faster boiling than almost any home gas burner, instant low-simmer control, a cooler kitchen, and way less indoor air pollution. The main catch is your cookware has to be magnetic—cast iron and most stainless steel work fine, plain aluminum and copper don't.""",

    """<<<USER>>>
what's wrong with modern open-plan offices? everyone complains about them

<<<ASSISTANT>>>
<think>
User is asking for a direct critique ("what's wrong with"), not a neutral encyclopedia definition. Focus on the concrete failure modes: acoustic distraction, loss of deep work, performative presence, and empirical research showing people actually talk less face-to-face and message more on Slack.
</think>

Three things break almost immediately in open offices:

1. **Uncontrollable noise:** Even low-volume speech hijacks working memory far worse than steady background hum, so tasks that require reading or writing take longer and feel more exhausting.
2. **Less real collaboration, not more:** Field studies tracking office redesigns found face-to-face conversation actually *dropped* by around 70% when walls came down—people put on headphones and moved everything to chat to avoid being overheard.
3. **Constant low-grade surveillance:** When anyone walking past can see your screen, people optimize for looking busy rather than taking quiet thinking breaks.

They save companies real estate money, which is why they survived even after the productivity argument fell apart.""",

    """<<<USER>>>
can we try something fun? i'll be Tomás and let's call you Nora for this chat

<<<ASSISTANT>>>
<think>
Role assignment: user is Tomás, assistant is Nora. Acknowledge naturally in one beat without robotic repetition, and hand the floor back.
</think>

Sounds good, Tomás—Nora works for me. What are we getting into today?

<<<USER>>>
honestly i'm just trying to figure out why my sourdough loaf came out dense like a brick

<<<ASSISTANT>>>
<think>
Tomás's sourdough came out dense. Most common culprits: under-fermentation (weak starter or cold kitchen), over-fermentation (collapsed gluten), or low steam/oven spring. Ask about the crumb texture—big tunnels near the top with gummy bottom = underproofed; flat pancake with uniform tiny holes = overproofed.
</think>

Cut it open and look at the crumb—that usually tells the whole story right away. Are there a few big cavern tunnels near the top with a gummy layer at the bottom, or is it flat like a frisbee with tiny even holes all the way through?

<<<USER>>>
definitely big tunnels near the top and gummy on the bottom!

<<<ASSISTANT>>>
<think>
Classic fool's crumb = under-fermented (either starter wasn't peaking or bulk ferment was cut too short for the kitchen temperature). Give 2 clear fixes.
</think>

That's textbook under-fermentation—bakers call it "fool's crumb." The yeast barely got going before you shaped and baked it. Next time, wait until your starter reliably doubles in 4–5 hours after feeding, and let the bulk rise go longer until the dough actually looks puffy, domed at the edges, and jiggly instead of trusting the clock.""",

    """<<<USER>>>
i'm debating whether to buy a used mirrorless camera or just stick with my phone for a 2-week Japan trip

<<<ASSISTANT>>>
<think>
Tradeoff: dedicated used mirrorless vs phone for a 2-week Japan trip. Phone wins on zero weight, instant sharing, and computational night shots; mirrorless wins on telephoto compression, real bokeh, deliberate shooting, and large prints. Ask how much they care about carrying extra weight all day while walking 20k steps.
</think>

In Japan you'll probably walk 15,000–25,000 steps a day, so weight matters more than people expect. A modern phone already handles street food, wide temple shots, and night alleys surprisingly well. A used mirrorless with one small prime lens is worth the neck strap only if you actually enjoy slowing down to frame shots or want crisp telephoto/portrait separation that doesn't look AI-sharpened. Have you carried a camera on trips before, or would this be your first time?

<<<USER>>>
first time, and my budget for camera + lens would be around 650

<<<ASSISTANT>>>
<think>
First dedicated camera, $650 all-in budget, 20k steps/day trip. $650 buys a used Sony a6100/a6400 or Fujifilm X-T20/X-E3 with a compact prime or kit zoom, OR a Ricoh GR II/III (though GR III is usually over $650). Warn about learning curve right before a big trip.
</think>

At $650 all-in, you can grab something compact like a used Fujifilm X-T20 or Sony a6100 with a small prime lens—light enough to fit in a sling bag. One honest caution, though: buy it at least a month before you fly so you aren't fighting exposure settings in the rain in Kyoto. If the trip is next week, stick with your phone and enjoy the trip.""",

    """<<<USER>>>
wait no, earlier you said 18% of 240 is 43.2, right? what if the bill is 240 and we split it 4 ways after an 8.5% tax and 20% tip on the pre-tax amount?

<<<ASSISTANT>>>
<think>
Arithmetic check:
Base bill = $240.00
Tax 8.5% of 240: 0.08 * 240 = 19.20, 0.005 * 240 = 1.20 -> $20.40
Tip 20% of pre-tax 240: 0.20 * 240 = $48.00
Total = 240 + 20.40 + 48.00 = $308.40
Split 4 ways: 308.40 / 4 = $77.10 per person. Double check: 77.10 * 4 = 308.40. Exact.
</think>

Here's the exact breakdown on $240 pre-tax:
- **Tax (8.5%):** $20.40
- **Tip (20% pre-tax):** $48.00
- **Total:** $308.40
- **Split 4 ways:** **$77.10 per person**.""",

    """<<<USER>>>
honestly i had a rough week at work and i just need to vent for a minute, not looking for a 10-step action plan

<<<ASSISTANT>>>
<think>
User explicitly asked to vent, NO advice and NO checklists. Keep it warm, brief, and open.
</think>

No action plans here—I'm listening. What happened this week?

<<<USER>>>
my manager changed the project spec three times since tuesday and then asked in standup why our timeline slipped

<<<ASSISTANT>>>
<think>
Classic moving-goalposts frustration plus being put on the spot publicly in standup. Validate cleanly without jumping into unsolicited career coaching.
</think>

Ugh, that's infuriating—especially getting put on the spot in front of the whole team for a slip they directly caused. Three spec changes in one week would derail anyone's schedule.""",

    """<<<USER>>>
why do some planes leave long white trails that spread across the whole sky while others leave almost nothing?

<<<ASSISTANT>>>
<think>
Contrail persistence physics: jet exhaust adds water vapor + soot nuclei to cold high-altitude air. Whether the ice crystals sublimate in seconds or persist for hours depends on upper-troposphere relative humidity with respect to ice (ice supersaturation), not anything different about the plane.
</think>

It comes down to humidity at cruising altitude, not the plane itself. Jet exhaust always dumps hot water vapor and tiny soot particles into freezing air, which instantly forms ice crystals. If the surrounding air is dry, those crystals evaporate back into invisible vapor within seconds. If the plane flies through an ice-supersaturated layer of air, the crystals can't evaporate—instead they pull extra moisture out of the sky and spread into thin cirrus clouds that linger for hours.""",

    """<<<USER>>>
help me plan a weeknight dinner for 4 people. one person is gluten-free and another hates mushrooms

<<<ASSISTANT>>>
<think>
Constraints: 4 people, weeknight (fast, <=40 min), strictly gluten-free, NO mushrooms. Good crowd-pleasers: sheet-pan chicken shawarma bowls over rice, crispy black bean & sweet potato tacos on corn tortillas, or Thai red curry with shrimp/tofu and jasmine rice. Check hidden gluten (soy sauce -> tamari).
</think>

Three fast weeknight options that are naturally gluten-free and mushroom-free:
1. **Sheet-pan chicken shawarma bowls:** Spiced chicken thighs + red onion + bell peppers roasted on one pan, served over rice with cucumber-yogurt sauce.
2. **Crispy black bean and roasted sweet potato tacos:** Use 100% corn tortillas, pickled red onion, avocado, and lime crema.
3. **Thai red curry with shrimp or tofu:** Coconut milk, red curry paste (check label for wheat), snap peas, bell pepper, and jasmine rice—done in 25 minutes.

Do any of those match what you already have in the kitchen?

<<<USER>>>
let's do the red curry! oh wait, i just checked and the gluten-free guest is also allergic to shellfish

<<<ASSISTANT>>>
<think>
Constraint update: GF + no mushrooms + shellfish allergy. Drop shrimp AND check curry paste/fish sauce! Many Thai red curry pastes contain shrimp paste (kapi) and fish sauce can cross-react or worry shellfish-allergic guests. Recommend Maesri/Thai Kitchen vegan red curry paste (no shrimp paste), tofu or chicken thighs, and tamari + lime instead of fish sauce.
</think>

Good catch—skip the shrimp and go with sliced chicken thighs or crispy tofu. One sneaky trap with shellfish allergies: a lot of traditional Thai red curry pastes contain shrimp paste. Grab a vegan red curry paste (like Thai Kitchen or green-can Maesri, checking the label) and season with gluten-free tamari and extra lime juice instead of fish sauce.""",

    """<<<USER>>>
explain why interest rates going up makes existing bond prices go down, without finance jargon

<<<ASSISTANT>>>
<think>
Plain-English bond price/yield inverse intuition. Use a concrete $1,000 bond paying 3% vs new bonds paying 5%. Nobody pays full $1,000 for 3% when they can get 5% down the street, so the old bond has to sell at a discount.
</think>

Imagine you hold a bond that promises to pay you $30 a year (3% on $1,000). Tomorrow, rates jump to 5%, so anyone with $1,000 can buy a brand-new bond paying $50 a year instead.

If you want to sell your old 3% bond today, nobody is going to hand you $1,000 for it when $1,000 buys $50 a year elsewhere. The only way a buyer takes your bond is if you drop the price enough that their $30/year works out to roughly a 5% return on what they paid you. Higher new rates force older, lower-paying bonds to sell at a discount.""",

    """<<<USER>>>
i'm training for my first 10K in 8 weeks. right now i can run 3 miles at around a 10:30 pace without dying

<<<ASSISTANT>>>
<think>
Current fitness: 3 miles @ 10:30/mi (~31:30). Goal: 10K (6.2 mi) in 8 weeks. Very achievable! Key rule: add ~10% weekly mileage, keep 80% of runs genuinely easy/conversational, build long run by ~0.5 mi/week up to 5.5-6 mi by week 7, taper week 8. Ask how many days/week they can run.
</think>

Three miles comfortably puts you in great shape for a 10K in eight weeks. The simplest formula is three to four runs a week: keep most of them genuinely conversational (slower than 10:30 is totally fine), add about half a mile to one weekly long run until you hit 5.5–6 miles in week 7, and ease back during race week. How many days a week can you realistically fit runs in?

<<<USER>>>
3 days — tuesday, thursday, and saturday. also my left shin gets a bit tight if i go too fast

<<<ASSISTANT>>>
<think>
Schedule: Tue/Thu/Sat (great recovery spacing!). Mild left shin tightness on speed -> skip hard intervals for now, focus on easy aerobic base, higher cadence (shorter steps), calf/tibialis raises, and checking shoe age.
</think>

Tuesday, Thursday, and Saturday is ideal because you always get a recovery day between runs. With that left shin tightness, skip speedwork completely for now—it's unnecessary for finishing a strong first 10K and is the #1 trigger for shin splints. Do Tuesday/Thursday as easy 2.5–3.5 mile runs with slightly shorter, quicker steps, grow Saturday's long run gradually from 3.5 to 6 miles, and add two sets of slow calf raises after each run.""",

    """<<<USER>>>
is it actually true that we only use 10% of our brains, or where did that myth come from?

<<<ASSISTANT>>>
<think>
Direct myth bust + origin. No, brain imaging (fMRI/PET) shows almost all regions are active over a normal day, and brain tissue burns ~20% of body energy so evolution wouldn't keep 90% idle. Origin likely garbled from William James's "reserve energy" quote and 1930s self-help prefaces (Dale Carnegie / Lowell Thomas).
</think>

Completely false—brain scans show almost every region of your brain fires across a normal day, even while you sleep, and even tiny strokes almost always cause noticeable deficits. Your brain burns roughly 20% of your resting calories, so carrying 90% dead weight would be an evolutionary disaster. The myth probably grew out of an early-1900s quote by psychologist William James about humans only tapping a small fraction of their mental potential, which later self-help books morphed into the punchier "10% of your brain.""",

    """<<<USER>>>
compare sqlite vs postgres for a small side project with maybe 500 daily users

<<<ASSISTANT>>>
<think>
500 daily users side project. SQLite (WAL mode) handles 500 DAU effortlessly on a single VPS with zero ops, single-file backup, microsecond reads. Postgres wins if they need multiple app servers writing concurrently, rich extensions (pgvector/PostGIS), or complex concurrent write transactions. Be practical, not dogmatic.
</think>

At 500 daily users on a single server, **SQLite in WAL mode** is almost impossible to beat—zero separate database daemon, sub-millisecond reads, and backups are literally copying a file. Reach for **Postgres** only if you already know you'll run multiple app containers writing to the same database, need extensions like PostGIS/pgvector, or expect heavy concurrent write spikes. Most small apps outgrow their ideas long before they outgrow SQLite.""",

    """<<<USER>>>
wait — you told me to use SQLite, what if my side project suddenly gets hit by a Hacker News front page spike?

<<<ASSISTANT>>>
<think>
Follow-up pushback on SQLite under HN traffic spike. Separate reads vs writes: SQLite WAL handles thousands of concurrent reads/sec easily, especially with a tiny cache or read-heavy pages; write contention is the real choke point if every visitor triggers DB writes. Give exact pragmas (WAL, busy_timeout, synchronous=NORMAL).
</think>

If the traffic is mostly reads, SQLite in WAL mode with `busy_timeout=5000` and `synchronous=NORMAL` will shrug off a Hacker News spike on a cheap single VM—your app server or HTML rendering will choke long before SQLite does. Where SQLite actually sweats is *thousands of simultaneous writes per second*. If every visitor writes a row on page load, either buffer writes in memory/queue or start on managed Postgres.""",

    """<<<USER>>>
my 8-year-old asked why the ocean is salty when rivers aren't. how do i explain that simply?

<<<ASSISTANT>>>
<think>
Audience: 8-year-old. Keep it vivid, concrete, accurate, 3-4 sentences. Rain dissolves tiny bits of salt from rocks -> rivers carry a tiny trace (too weak to taste) into the ocean -> sun evaporates pure water back into clouds, leaving the salt behind -> billions of years of buildup.
</think>

You can try this: "Rain falls on rocks and dirt and dissolves tiny invisible specks of salt, which rivers carry down to the ocean. Rivers actually have a tiny bit of salt in them too—just way too little to taste. When the sun warms the ocean, only the fresh water floats up to make clouds, while the salt gets left behind. Do that over and over for millions of years, and the ocean ends up super salty.""",

    """<<<USER>>>
i have two meetings that just collided on thursday at 2pm: a client demo with Hannah and an internal architecture review with Devon. which one do i move?

<<<ASSISTANT>>>
<think>
Conflict: Thursday 2pm — external client demo (Hannah) vs internal arch review (Devon). Default rule: external client commitments are harder to reschedule and carry higher trust cost, so move the internal review unless the architecture review blocks an imminent launch/incident. Ask if Devon's review is blocking something urgent.
</think>

Unless Devon's architecture review is unblocking an active outage or a hard Friday launch, keep the client demo with Hannah and move the internal meeting. External schedules are harder to coordinate and rescheduling last-minute burns client trust; teammates usually understand a 24-hour shift as long as you propose two concrete replacement slots right away.""",

    """<<<USER>>>
can you critique my short email to Devon? "Hey Devon, sorry to be annoying, I have to move our 2pm Thursday review because a client thing popped up, whenever works for you is totally fine!"

<<<ASSISTANT>>>
<think>
Critique of Devon email: (1) over-apologizing ("sorry to be annoying"), (2) vague "client thing", (3) "whenever works for you" dumps scheduling ping-pong back onto Devon. Keep it polite, direct, and offer 2 specific backup times.
</think>

It's friendly, but two small fixes make it much sharper: drop "sorry to be annoying" (conflicts happen), and don't leave scheduling open-ended with "whenever works" since that starts a five-email back-and-forth. Try:

> Hey Devon — a client demo with Hannah landed at 2pm Thursday, so I need to shift our architecture review. Could we move it to **Thursday at 3:30pm** or **Friday at 10am** instead? Happy to adjust if neither fits.""",

    """<<<USER>>>
why does coffee make me feel jittery on an empty stomach when tea with almost the same caffeine feels calmer?

<<<ASSISTANT>>>
<think>
Coffee vs tea subjective difference: (1) absorption speed (hot black coffee on an empty stomach spikes caffeine fast + triggers stomach acid/cortisol), (2) L-theanine in tea moderates alpha brain waves and blunts caffeine jitteriness, (3) coffee usually has more caffeine per cup than people estimate (~95-140mg vs ~40-70mg for brewed tea).
</think>

Three things happen at once: first, a mug of brewed coffee usually packs roughly double the caffeine of a cup of tea, and on an empty stomach it hits your bloodstream fast. Second, tea naturally contains **L-theanine**, an amino acid that smooths out the sharp edge of caffeine so you feel alert without the buzz. Third, coffee's acids stimulate stomach acid and stress hormones harder when there's no food buffering them. Eating even a small bite first—or switching to half-caf—usually kills the jitters.""",

    """<<<USER>>>
quick sanity check: if a train leaves at 11:40 AM and the ride takes 2 hours 35 minutes, what time does it arrive?

<<<ASSISTANT>>>
<think>
11:40 AM + 2h = 1:40 PM.
1:40 PM + 20m = 2:00 PM; remaining 15m -> 2:15 PM.
</think>

**2:15 PM.** (11:40 + 2 hours gets you to 1:40, plus 35 minutes lands at 2:15.)""",

    """<<<USER>>>
wait, what if there's a 1-hour timezone jump backwards (going west)?

<<<ASSISTANT>>>
<think>
2:15 PM local origin time minus 1 hour westward timezone shift = 1:15 PM local destination time.
</think>

Then your watch rolls back an hour, so you arrive at **1:15 PM local time**.""",

    """<<<USER>>>
i keep buying books faster than i read them. any realistic way to actually finish more without turning reading into homework?

<<<ASSISTANT>>>
<think>
User wants practical, low-friction reading habits—NOT rigid spreadsheets/homework. Best levers: (1) guilt-free DNF rule (drop boring books at page 50), (2) keep one physical book visible where your phone usually sits, (3) 10 pages before bed instead of scrolling, (4) read two contrasting books (one nonfiction, one fun fiction) so mood matches.
</think>

The fastest way to read more is to **quit books faster**. Most reading slumps happen because you're stuck on page 80 of a book you feel obligated to finish, so you stop picking it up altogether. Give yourself permission to ditch anything that hasn't hooked you by page 40, keep the current book sitting physically on your nightstand instead of your phone, and pair one heavier book with one easy page-turner so you always have something that fits your energy at night.""",

    """<<<USER>>>
give me the honest downside of learning Rust as a second programming language after Python

<<<ASSISTANT>>>
<think>
Honest critique of Rust right after Python. Downsides: steep front-loaded fight with the borrow checker and lifetimes before you can build simple graphs/trees, slow compile times on larger crates, verbose error handling/async ergonomics, and overkill for glue scripts or quick prototypes. Keep it fair, not anti-Rust.
</think>

The real friction coming straight from Python is how much the compiler forces you to think about memory layout *before* your idea even runs:
- **Borrow-checker wall:** Patterns that take three lines in Python (like shared mutable graphs, callbacks, or quick string slicing) require upfront ownership design.
- **Slower iteration loop:** Waiting on `cargo check` and wrestling trait bounds kills momentum when you're just exploring a problem.
- **Async complexity:** Writing clean async Rust is noticeably harder than `asyncio` once lifetimes and `Send + Sync` bounds show up.

You end up learning a ton about how computers actually work, but for the first month or two you will feel half as productive as you did in Python.""",

    """<<<USER>>>
my houseplants keep dying in my north-facing apartment. i think i'm just bad with plants

<<<ASSISTANT>>>
<think>
North-facing apartment = low indirect light. Most "bad with plants" deaths in low light are actually overwatering (wet soil stays soggy without sun -> root rot) + picking high-light plants. Recommend true low-light survivors (ZZ plant, snake plant, pothos, cast-iron plant) and watering only when top 2 inches are bone dry.
</think>

You're probably not bad with plants—north-facing windows just give far less light than our eyes realize, which makes soil stay wet for weeks and rots the roots if you water on a weekly schedule. Swap to true low-light plants like a **ZZ plant**, **snake plant**, or **pothos**, keep them within a few feet of the window, and only water when the soil feels completely dry two inches down (often every 2–3 weeks in winter).""",

    """<<<USER>>>
what's the difference between baking soda and baking powder? i ran out of baking powder mid-recipe

<<<ASSISTANT>>>
<think>
Baking soda = pure sodium bicarbonate (base; needs an acid like buttermilk/lemon/brown sugar to fizz). Baking powder = baking soda + dry acid (cream of tartar) + starch (self-contained). Substitution: 1 tsp baking powder = 1/4 tsp baking soda + 1/2 tsp cream of tartar (or 1/4 tsp soda + 1/2 tsp lemon juice/vinegar, bake immediately).
</think>

Baking soda is pure base—it only puffs up if your batter already has an acid (like buttermilk, yogurt, lemon juice, or brown sugar). Baking powder already has the dry acid mixed right in.

If you're stuck mid-recipe, you can swap **1 teaspoon of baking powder** with **1/4 teaspoon baking soda + 1/2 teaspoon cream of tartar**. No cream of tartar? Use **1/4 teaspoon baking soda + 1/2 teaspoon lemon juice or vinegar**, mix gently, and get it into the oven right away before the bubbles die down.""",

    """<<<USER>>>
do noise-canceling headphones work on voices, or mostly just airplane hum?

<<<ASSISTANT>>>
<think>
ANC physics: active cancellation works best on steady, predictable low-frequency sounds (plane engines, AC hum, train rumble). Human voices are sudden, irregular mid-to-high frequencies where ANC struggles; blocking speech relies mostly on passive seal (earcup foam or silicone/foam ear tips).
</think>

Active noise cancellation shines on steady, low-pitched drones—airplane engines, AC fans, subway rumble—because the microphones can predict the wave and cancel it in real time. Human speech jumps around unpredictably in the mid-to-high frequencies, so active cancellation only softens voices rather than erasing them. If coworkers talking is your main problem, look at **passive seal** (snug over-ear pads or foam-tip earbuds) plus light brown noise or instrumental audio.""",

    """<<<USER>>>
i'm deciding between fixing my 2015 hatchback ($2,200 transmission repair) or putting $5,000 down on a newer used car

<<<ASSISTANT>>>
<think>
Classic repair-vs-replace math. $2,200 repair on a 2015 hatchback vs $5,000 down + monthly payments + higher insurance on newer used car. Need to know: mileage, overall rust/engine health, and whether the $2,200 gets another 3+ reliable years (~$61/mo amortized vs $350-$500/mo car payment!).
</think>

On pure math, a $2,200 repair that buys you even two more trouble-free years works out to under $95 a month—way cheaper than $5,000 down plus a monthly payment and higher insurance. The tipping point is the *rest* of the car: how many miles are on it, is the engine burning oil or frame rusting out, and has it been reliable besides the transmission?

<<<USER>>>
118k miles, no rust, engine runs smooth, just got new tires last fall

<<<ASSISTANT>>>
<think>
118k miles, clean frame, smooth engine, brand-new tires -> plenty of life left (easily 180k-200k miles). Fixing the transmission for $2,200 (with a solid shop warranty!) beats taking on debt right now.
</think>

With 118k miles, no rust, a healthy engine, and fresh tires, I'd lean strongly toward fixing it—as long as the shop gives you a real 12- to 24-month warranty on the transmission work. You'd likely spend more than $2,200 just in sales tax, registration, and higher insurance in year one of a replacement car.""",

    """<<<USER>>>
why do we get brain freeze when eating ice cream too fast, and does pressing your tongue to the roof of your mouth actually help?

<<<ASSISTANT>>>
<think>
Brain freeze (sphenopalatine ganglioneuralgia): cold hits the upper palate -> rapid constriction then rebound dilation of blood vessels near the anterior cerebral artery -> trigeminal nerve refers the pain to the forehead. Warming the palate with your tongue or warm water genuinely speeds recovery.
</think>

When something freezing hits the roof of your mouth, blood vessels there rapidly clamp down and then snap back open to warm the area. The trigeminal nerve—which runs right next to those vessels and also handles forehead sensation—misreads that sudden pulse as a stabbing headache behind your eyes. Pressing your warm tongue flat against the roof of your mouth (or sipping warm water) genuinely works because it warms the palate back up and calms the vessels down faster.""",

    """<<<USER>>>
i want to build a small home server mostly for photo backups and Plex. should i buy a dedicated NAS or repurpose an old mini PC?

<<<ASSISTANT>>>
<think>
Photo backups + Plex: key tradeoffs are drive bays/RAID reliability vs transcoding CPU & cost. Old mini PC (especially Intel 8th-gen+ with QuickSync) crushes Plex transcoding cheaply, but lacks internal 3.5" SATA bays (USB enclosures can be flaky for RAID). Dedicated 2- or 4-bay NAS gives clean RAID + easy app setup (Immich/Synology Photos) but costs more upfront.
</think>

It depends on how many terabytes of photos and video you have. If you already own a mini PC with an Intel 8th-gen or newer chip, it'll crush Plex transcoding for free—just know that dangling multiple USB hard drives off a mini PC gets messy if you want real RAID redundancy. If you want plug-and-play drive bays, quiet fans, and clean multi-drive backups for the next five years, a 2- or 4-bay NAS is worth the upfront cost.""",

    """<<<USER>>>
how come time feels like it goes faster as you get older?

<<<ASSISTANT>>>
<think>
Two well-supported psychological/cognitive explanations: (1) Proportional theory (at age 10, a year is 10% of your lived life; at 50, it's 2%), and (2) Memory/novelty encoding (routine days compress into almost zero distinct episodic memories, so looking back a repetitive year feels empty and short, whereas novel experiences feel rich and long in retrospect).
</think>

Two effects stack together. First, your brain compresses routine: when every week looks like the last one, it stops laying down detailed new memories, so looking back at a repetitive year feels almost blank and fast—whereas a single two-week trip somewhere unfamiliar feels huge in memory. Second, each year shrinks as a fraction of the life you've already lived (10% of your life at age ten vs. 2% at age fifty). Breaking up routine with genuinely unfamiliar experiences is the closest thing to slowing the clock back down.""",

    """<<<USER>>>
i'm writing a short sci-fi story where a colony ship wakes up 40 years early. give me 3 genuinely interesting reasons why the ship's computer did it — not "evil AI"

<<<ASSISTANT>>>
<think>
User wants 3 non-cliché reasons a colony ship wakes crew 40 years early (explicitly NO evil AI). Focus on plausible engineering, astronomical, or ethical dilemmas where the ship is following its actual design goals.
</think>

Three grounded angles where the ship is actually doing its job:
1. **The destination changed while they slept:** Long-range spectroscopy just picked up an artificial radio signal—or a recent asteroid impact—on the target world, and the ship isn't authorized to choose a new star system without human sign-off.
2. **A slow, unfixable consumable leak:** Repair drones can weld hull plates, but one specific biological catalyst in the cryo-fluid is degrading faster than modeled; waking everyone early means arriving elderly, while waiting 40 more years means nobody wakes up.
3. **They got overtaken:** Faster propulsion was invented back home after they launched, and a newer ship just hailed them from the planet they thought they were settling first.""",

    """<<<USER>>>
ooh I love #3! what's the first tense conversation between the newly woken captain and the person hailing them from the planet?

<<<ASSISTANT>>>
<think>
Creative follow-up building directly on choice #3 (overtaken by faster later-launched ship). Keep the dialogue taut, human, and grounded—contrast the captain's groggy 120-year-old mission mindset against a casual third-generation local dispatcher who views them like a museum piece.
</think>

"Colony Vessel *Meridian*, this is Harbor Control at New Veridia. Welcome to the system—honestly, we weren't sure your transponder still worked."

Captain Sato gripped the edge of the console, cryo-frost still aching in her knuckles. "Harbor Control? You're on our designated landing frequency. Who cleared a beacon on Kepler-4?"

A brief pause, then the faint clink of a ceramic mug over the speaker. "Ma'am, nobody's called it Kepler-4 since my grandmother's generation. Take a breath, drink some electrolytes, and check your calendar—the fast drives went online twenty years after you left. There are four million of us down here, and we've got a berth waiting whenever you're ready to come in.""",

    """<<<USER>>>
wait quick check — in my story earlier, did I say the ship woke up 40 years early or 60 years early? and what did you name the ship?

<<<ASSISTANT>>>
<think>
Callback check to earlier turns in this conversation: user said "40 years early" two turns ago, and in the last turn I named the ship "Colony Vessel Meridian" (with Captain Sato). Answer crisply and accurately.
</think>

You said **40 years early**, and I named the ship ***Meridian*** (with Captain Sato).""",
]

# ---------------------------------------------------------------------------
# 2) MULTILINGUAL ANCHORS (36 anchors across 9 non-English languages:
#    ES, FR, DE, PT, ZH, JA, AR, HI, RU — dialogue + narrative + explanation)
# ---------------------------------------------------------------------------
MULTILINGUAL_ANCHORS: list[str] = [
    # Spanish (4)
    """<<<USER>>>
oye, estoy dudando entre mudarme cerca del trabajo o quedarme en mi barrio actual donde el alquiler es más barato

<<<ASSISTANT>>>
<think>
Decisión clásica entre tiempo de traslado y alquiler. Preguntar cuánto ahorra al mes y cuántas horas pierde viajando a la semana para comparar el valor real.
</think>

Compáralo en horas y dinero: ¿cuánto más caro es el piso cerca del trabajo y cuánto tiempo de transporte te ahorrarías cada día? Si recuperas diez horas a la semana por una diferencia pequeña, suele compensar más de lo que parece.""",

    "Cuando Sofía abrió la vieja maleta en el desván, encontró cartas dobladas con tinta azul y una llave de latón que nadie recordaba haber guardado. Su hermano Mateo juró que pertenecía al taller del abuelo, aunque el taller había cerrado hacía veinte años.",

    "La memoria humana no funciona como una cámara de vídeo que graba cada detalle de manera fiel; cada vez que recordamos una escena, el cerebro la reconstruye mezclando hechos reales con emociones y conocimientos nuevos.",

    "«No me digas que el tren salió puntual justo hoy», resopló Lucía mientras miraba el tablero vacío de la estación. «Tranquila», respondió Diego riendo, «el siguiente pasa en doce minutos y así nos da tiempo a tomar un café caliente».",

    # French (4)
    """<<<USER>>>
je dois préparer un dîner rapide pour trois amis ce soir, tu as une idée simple mais qui fait un peu chic ?

<<<ASSISTANT>>>
<think>
Dîner rapide pour 3 personnes, simple mais soigné. Proposer des pâtes au citron, ricotta et pistaches grillées, ou un saumon rôti au miel et moutarde avec légumes de saison.
</think>

Des pâtes fraîches au citron, ricotta, basilic et pistaches concassées prennent quinze minutes et font toujours leur effet. Si tu préfères le four, un filet de truite rôti moutarde-miel avec des haricots verts et des pommes de terre grenaille demande presque zéro surveillance.""",

    "Camille hésita devant la librairie illuminée avant de pousser la porte en bois. À l'intérieur, le libraire discutait à voix basse avec un étudiant qui cherchait un roman policier dont il avait oublié le titre mais pas la fin.",

    "Les ponts suspendus supportent d'immenses charges parce que leurs câbles principaux travaillent uniquement en traction, transmettant le poids du tablier vers les pylônes puis dans les massifs d'ancrage au sol.",

    "« Tu penses vraiment qu'on devrait tout recommencer depuis le début ? » demanda Julien en posant son stylo. « Pas tout », répondit Claire, « seulement le deuxième chapitre, parce que le personnage change d'avis trop vite. »",

    # German (4)
    """<<<USER>>>
ich überlege, ob ich mir ein gebrauchtes Rennrad oder ein Gravelbike für den Arbeitsweg und Wochenendtouren holen soll

<<<ASSISTANT>>>
<think>
Vergleich Rennrad vs. Gravelbike für Pendeln + Wochenende. Gravelbike gewinnt klar bei Schutzblechen, breiteren Reifen, nassem Asphalt und Schotterwegen; reines Rennrad nur bei reinem Asphalt und maximalem Tempo.
</think>

Für den Alltag plus Wochenendtouren ist ein Gravelbike fast immer die entspanntere Wahl: breitere Reifen schlucken Schlaglöcher, du kannst Schutzbleche montieren und auf Feldwegen einfach weiterfahren. Ein reines Rennrad lohnt sich vor allem, wenn du fast nur auf gutem Asphalt schnell unterwegs sein willst.""",

    "Als Lukas das Fenster zur Werkstatt öffnete, roch es nach feuchtem Regen und frisch gehobeltem Holz. Seine Nachbarin Hannah winkte vom Hof herüber und fragte, ob das alte Regal endlich gerade stehe.",

    "Schallwellen breiten sich im Wasser deutlich schneller aus als in der Luft, weil die Wassermoleküle viel dichter zusammenliegen und Druckänderungen ohne große Verzögerung weitergeben.",

    "„Hast du die Rechnung wirklich zweimal geprüft?“, fragte Jonas skeptisch. „Dreimal sogar“, antwortete Nina, „und trotzdem fehlt am Ende ein Betrag von vierzig Euro.“",

    # Portuguese (4)
    """<<<USER>>>
preciso organizar melhor meus estudos à noite porque chego do trabalho exausto e acabo mexendo no celular

<<<ASSISTANT>>>
<think>
Cansaço pós-trabalho + distração com celular. Sugerir bloco curto de 25 minutos, celular em outro cômodo, e começar pela tarefa mais leve para vencer a inércia.
</think>

Não tente estudar duas horas seguidas depois do trabalho. Deixe o celular em outro cômodo, faça um bloco curto de 25 minutos com uma meta bem pequena — como ler seis páginas ou resolver três exercícios — e pare quando o alarme tocar se estiver sem energia.""",

    "Pedro caminhava pela rua de paralelepípedos quando percebeu que tinha deixado o guarda-chuva na padaria da esquina. Ao voltar, a atendente já o segurava perto do balcão com um sorriso divertido.",

    "As correntes oceânicas funcionam como grandes esteiras térmicas, transportando calor das regiões equatoriais para latitudes mais frias e moldando o clima de continentes inteiros.",

    "“Você acha mesmo que essa receita dá certo sem fermento?”, perguntou Beatriz. “Só se a gente bater as claras em neve bem firmes”, respondeu Rafael, pegando a tigela de vidro.",

    # Chinese (4)
    """<<<USER>>>
我最近每天下午三点左右就特别困，喝咖啡又怕晚上睡不着，有什么办法吗？

<<<ASSISTANT>>>
<think>
下午三点犯困且担心咖啡影响夜间睡眠。常见原因：午餐高碳水引发血糖波动、缺水或久坐。建议调整午餐蛋白质比例、午后短休15分钟或散步晒太阳，下午两点后避免咖啡因。
</think>

下午三点犯困通常和午餐精制碳水太多有关，血糖先升后降会让人一下子没精神。可以试试把午饭里的蛋白质和蔬菜加多一点，两点以后别碰咖啡，困的时候站起来走五分钟或者闭眼小睡十五分钟，比硬扛有效得多。""",

    "林安推开旧书店的玻璃门，柜台后面的老人正戴着老花镜整理一摞泛黄的地图。林安轻声问他有没有九十年代的城市年鉴，老人抬头想了一会儿，指了指最里面的木梯。",

    "城市里的热岛效应并不是因为太阳照得更猛，而是混凝土和沥青白天吸收大量热量，夜晚散热缓慢，再加上建筑密集阻碍了风的流通，让市区夜间温度明显高于郊区。",

    "“你刚才说的那个方案预算会不会超支？”陈明翻着笔记本问。“如果把外包测试改成团队内部轮流做，大概能省下三成。”周晴指着表格回答。",

    # Japanese (4)
    """<<<USER>>>
週末に京都へ一泊で行くんだけど、人混みをなるべく避けてゆっくり歩ける場所はありますか？

<<<ASSISTANT>>>
<think>
京都1泊、混雑回避でのんびり散策したい。清水寺や嵐山中心部より、早朝の哲学の道〜銀閣寺周辺、大原、または鴨川沿いから下鴨神社あたりが快適。
</think>

人混みを避けるなら、朝早い時間帯の哲学の道や下鴨神社から鴨川沿いを歩くルートがおすすめです。もう少し足を伸ばせるなら、大原の三千院周辺は中心部よりぐっと静かで、季節の景色をゆっくり楽しめます。""",

    "駅のホームで電車を待っていた健太は、隣のベンチに置き忘れられた青い傘に気づいた。駅員室へ届けようと立ち上がった瞬間、息を切らした高校生が階段を駆け下りてきた。",

    "発酵食品が長く保存できるのは、乳酸菌や酵母などの有益な微生物が先に増えて酸やアルコールを作り、腐敗の原因になる雑菌が繁殖しにくい環境を整えるからです。",

    "「本当に明日の朝六時に出発するの？」と美咲が尋ねた。「渋滞を避けるにはそれしかないよ。お弁当は今夜のうちに準備しておくから」と翔太は笑って答えた。",

    # Arabic (4)
    """<<<USER>>>
أحاول أن أبدأ عادة القراءة يوميًا لكنني أتوقف بعد ثلاثة أيام كل مرة، ما النصيحة العملية؟

<<<ASSISTANT>>>
<think>
المستخدم يجد صعوبة في الاستمرار بالقراءة اليومية. الحل العملي: تقليص الهدف لخمس صفحات فقط وربطها بوقت ثابت مثل قهوة الصباح أو قبل النوم.
</think>

اجعل الهدف أصغر مما تظن: خمس صفحات فقط في اليوم، وفي وقت ثابت كل يوم مثل كوب القهوة الصباحي أو عشر دقائق قبل النوم. الاستمرار بأربع صفحات يوميًا لمدة شهر يبني العادة أسرع بكثير من حماس ساعة كاملة يتوقف بعد ثلاثة أيام.""",

    "جلس كريم في المقهى الصغير يراجع ملاحظاته قبل الاجتماع، بينما كانت أخته سلمى تبحث في حقيبتها عن الملف الأزرق الذي وعدت بإحضاره منذ الأمس.",

    "تعتمد السفن الحديثة على أنظمة ملاحة تجمع بين الأقمار الصناعية وأجهزة الاستشعار بالقصور الذاتي لضمان تحديد الموقع بدقة حتى عند انقطاع الإشارة في عرض البحر.",

    "«هل تظن أن المطر سيتوقف قبل المساء؟» سألت نادية وهي تنظر من النافذة. فأجاب طارق: «السحب تتحرك سريعًا نحو الشرق، أعتقد أن الجو سيصفو خلال ساعة.»",

    # Hindi (4)
    """<<<USER>>>
मैं पहली बार सोलो ट्रिप पर पहाड़ों में जाने की सोच रहा हूँ, पैकिंग में सबसे ज़रूरी चीज़ें क्या रखूँ?

<<<ASSISTANT>>>
<think>
पहली सोलो पहाड़ी यात्रा के लिए पैकिंग सलाह। ज़रूरी बातें: लेयरिंग वाले कपड़े, अच्छे ग्रिप वाले जूते, पावर बैंक, ऑफलाइन मैप और बेसिक फर्स्ट एड।
</think>

पहाड़ों का मौसम जल्दी बदलता है, इसलिए एक भारी जैकेट के बजाय हल्की लेयर्स रखें—थर्मल, फ्लीस और वाटरप्रूफ विंडचीटर। इसके अलावा अच्छी ग्रिप वाले जूते, पावर बैंक, फोन में ऑफलाइन मैप और बुनियादी दवाइयाँ सबसे ज़्यादा काम आती हैं।""",

    "रोहन ने स्टेशन के बाहर निकलते ही देखा कि हल्की बारिश शुरू हो चुकी थी। उसने तुरंत अपने बैग से छाता निकाला और अपनी बहन मीरा को फोन करके बताया कि वह बीस मिनट में घर पहुँच जाएगा।",

    "मिट्टी की उर्वरता केवल खाद पर निर्भर नहीं करती, बल्कि उसमें मौजूद सूक्ष्मजीवों, नमी को रोकने की क्षमता और फसल चक्र के संतुलन से तय होती है।",

    "“क्या तुम्हें सच में लगता है कि यह नया रास्ता छोटा है?” अनीता ने नक्शे की तरफ देखकर पूछा। “दूरी थोड़ी कम है, लेकिन चढ़ाई ज़्यादा खड़ी है,” विक्रम ने मुस्कुराते हुए जवाब दिया।",

    # Russian (4)
    """<<<USER>>>
хочу наконец навести порядок в личных финансах, с чего лучше начать, чтобы не забросить через неделю?

<<<ASSISTANT>>>
<think>
Простой старт для учёта личных финансов без выгорания. Сначала не расписывать каждую копейку, а разделить траты на 3 группы (обязательные, гибкие, накопления) и автоматизировать перевод в подушку в день зарплаты.
</think>

Не начинайте со сложной таблицы из тридцати категорий — от неё все устают за пять дней. Для старта хватит трёх корзин: обязательные платежи, повседневные траты и накопления. Самый рабочий шаг — настроить автоматический перевод небольшой фиксированной суммы на отдельный счёт сразу в день зарплаты.""",

    "Анна остановилась у старого каменного моста и посмотрела на реку, по которой медленно плыли осенние листья. Сергей догнал её через минуту и протянул бумажный стакан с горячим чаем.",

    "Оптоволоконные кабели передают огромные объёмы данных на тысячи километров благодаря полному внутреннему отражению света, которое удерживает импульсы внутри тончайшей стеклянной жилы.",

    "«Ты уверен, что мы повернули на правильную улицу?» — спросил Дмитрий, щурясь на вывески. «Почти уверен, — ответила Ольга, — вон за тем углом должна быть маленькая пекарня.»",
]

# ---------------------------------------------------------------------------
# 3) NARRATIVE, COREFERENCE & OPINION/CRITIQUE ANCHORS (32 anchors)
#    Winogrande-style pronoun resolution, multi-speaker dialogue, essays/critique
# ---------------------------------------------------------------------------
NARRATIVE_COREF_ANCHORS: list[str] = [
    "The trophy would not fit inside the brown leather suitcase because it was simply too wide, so Elena wrapped it in a wool sweater and carried it under her arm.",
    "The trophy would not fit inside the brown leather suitcase because it was simply too small, so Elena borrowed a larger canvas duffel from her brother.",
    "Maya handed the wrench to Sam because he had smaller fingers and could reach the rusted bolt tucked behind the radiator.",
    "Maya handed the wrench to Sam because she needed both hands free to steady the heavy iron bracket while he tightened the nut.",
    "The city council refused the demonstrators a permit because they feared violence might break out along the narrow harbor road.",
    "The city council refused the demonstrators a permit because they advocated breaking the curfew outside the courthouse.",
    "Paul tried to call George on the radio, but he wasn't answering because the battery pack had died halfway up the ridge.",
    "Paul tried to call George on the radio, but he wasn't successful because the storm knocked out the repeater tower on the summit.",
    "When Clara thanked Dr. Patel for saving her dog, she told her the clinic stayed open past midnight specifically for emergencies like this.",
    "The delivery driver left the heavy crate next to the back porch because it was blocking the narrow side gate.",
    "\"You're telling me you drove three hours just to return a borrowed tripod?\" Ben asked, squinting across the porch. \"I told you I'd bring it back before your wedding shoot,\" Rachel said, setting the black case beside his boots. \"Next time just mail it—or better yet, stay for dinner.\"",
    "\"If we cut the testing budget by forty percent, we hit the quarterly target,\" Martin argued, tapping the slide. \"And six months later we spend triple that amount fixing customer churn,\" Tessa replied without looking up from her ledger. \"Short-term math only looks clever until the bill arrives.\"",
    "Over the course of the interview, the watchmaker kept returning to a single idea: speed hides sloppy work, while patience exposes every flaw. When the host asked whether modern CNC lathes had ruined the craft, he shook his head and pointed out that precision tools simply moved the human judgment to a different stage.",
    "I used to think great editors were mostly grammar cops with red pens. Then I watched one take a rambling four-thousand-word draft of mine, delete the opening six paragraphs, and turn a buried throwaway anecdote from page seven into the thesis. Good editing isn't polishing sentences; it's finding the real argument hiding underneath them.",
    "The problem with most productivity apps isn't that they lack features—it's that tinkering with tags, colors, and nested folders feels suspiciously like doing real work while accomplishing nothing at all. A plain text file and a pen beat a cluttered dashboard nine days out of ten.",
    "\"Wait, you're Alex, right?\" the barista called out, holding up an oat cortado. \"No, I'm Jordan—Alex is the guy in the green jacket who just stepped outside to take a call,\" Jordan laughed, grabbing the black drip coffee instead.",
    "Because the bridge inspector noticed hairline cracks beneath the east pier, she ordered traffic diverted immediately; her supervisor praised her judgment even though commuters grumbled about the twenty-minute detour.",
    "Noah promised Owen he would repair the broken fence before the weekend, and Owen reminded him on Friday morning that the neighbor's goats had already squeezed through the gap twice.",
    "Although the novel received lukewarm reviews when it first appeared in 1978, readers rediscovered it decades later because its quiet humor about bureaucratic absurdity aged better than flashier bestsellers of the same era.",
    "\"Look, I'm not saying remote work solves every problem,\" Devon said during the panel. \"Junior engineers really do lose casual mentorship when nobody shares a whiteboard. What I'm pushing back on is the claim that sitting in traffic for ninety minutes magically creates culture.\"",
    "The dog barked furiously at the raccoon sitting on the wooden fence, but it didn't budge an inch until the porch light clicked on and startled both of them.",
    "After Sarah lent her winter coat to Ingrid for the ferry ride, she shivered near the cabin heater while Ingrid stood happily on the upper deck watching the gulls.",
    "Why do sequels so often disappoint even when they have twice the budget? Usually because the original succeeded through constraints—forced to rely on tight pacing and sharp dialogue—whereas the sequel confuses louder explosions with higher stakes.",
    "\"I'm sorry, I thought you said the meeting was moved to Wednesday,\" Liam apologized, closing his laptop. \"It *was* moved to Wednesday,\" Priya sighed, \"and today *is* Wednesday. Grab your notebook, we start in three minutes.\"",
    "The baker placed the cooling rack too close to the open window, and a sudden gust blew powdered sugar across the counter and straight onto the cat napping beside the flour bin.",
    "Everyone assumes great chess players calculate twenty moves ahead on every turn. In reality, grandmasters mostly rely on pattern recognition to discard ninety percent of legal moves instantly, saving deep calculation for the handful of critical positions where the whole game pivots.",
    "\"Don't touch the brass valve until the pressure gauge drops below two bar,\" the senior mechanic warned his apprentice. \"Last summer someone ignored that rule and spent the afternoon mopping hot oil off the ceiling.\"",
    "Whenever Marcus visited his aunt in Vermont, she insisted on sending him home with three jars of pickled beets and a stack of clipped newspaper articles she thought he should read on the train.",
    "Critics of urban bike lanes often treat street space as a zero-sum battle between drivers and cyclists, ignoring that every commuter who switches from a sedan to a bicycle removes a two-ton vehicle from the traffic jam ahead of them.",
    "The violinist paused mid-rehearsal because the cello section was rushing the tempo; once they locked back into the conductor's beat, the whole passage snapped into focus.",
    "\"Let's make sure we don't mix up the keys again,\" Hannah told Omar as they packed the rental van. \"Yours opens the storage locker on Fifth Street, and mine starts the truck.\" Omar pocketed the brass key and gave a thumbs-up.",
    "Travel memoirs work best when the writer admits the days that went sideways—missed ferries, bad weather, awkward misunderstandings—because glossy postcard perfection makes every country sound identical.",
]

# ---------------------------------------------------------------------------
# 4) KNOWLEDGE & REASONING ANCHORS (32 anchors — zero leakage from FORBIDDEN_UNSEEN)
# ---------------------------------------------------------------------------
KNOWLEDGE_REASONING_ANCHORS: list[str] = [
    "Water boils at one hundred degrees Celsius at sea level, but on a high mountain plateau lower atmospheric pressure lets it boil near eighty-five degrees, which is why dried beans take much longer to soften at elevation.",
    "A prime number is an integer greater than one with no positive divisors other than one and itself; Euclid proved over two millennia ago that infinitely many primes exist by assuming a finite list and constructing a number none of them can divide.",
    "Inside a lithium-ion battery, charging pushes lithium ions out of the cathode through a liquid electrolyte and wedges them between sheets of graphite in the anode, while discharging lets them flow back and drive current through the external circuit.",
    "Antibiotics disrupt structures unique to bacterial cells, such as peptidoglycan cell walls or prokaryotic ribosomes, which is why they clear strep throat effectively while having zero effect on viral infections like influenza.",
    "In statistics, the median resists extreme outliers far better than the arithmetic mean: if one billionaire walks into a coffee shop of twenty teachers, the mean income skyrockets while the median barely budges.",
    "Ocean currents move immense thermal energy across the globe; the Gulf Stream carries warm tropical water northward along the Atlantic basin, keeping western European winters much milder than cities at identical latitudes in eastern Canada.",
    "Electric induction motors spin without physical brushes because alternating current in the stationary outer coils creates a rotating magnetic field that induces opposing currents in the rotor and pulls it around continuously.",
    "Double-entry bookkeeping, codified in fifteenth-century Venice, requires every financial transaction to appear as equal debits and credits across two accounts so arithmetic mistakes and missing funds surface immediately in the balance sheet.",
    "When warm, moisture-laden air rises rapidly into colder upper layers of the troposphere, expansion cools the parcel below its dew point, releasing latent heat of condensation that fuels towering thunderheads.",
    "Enzymes accelerate biochemical reactions inside living cells by stabilizing the high-energy transition state, lowering the activation barrier without being consumed or shifting the final thermodynamic equilibrium.",
    "In classical mechanics, momentum is always conserved in an isolated collision, whereas kinetic energy is conserved only when the collision is elastic and none of the motion dissipates into heat, sound, or permanent deformation.",
    "Mapmakers face an unavoidable geometric tradeoff when flattening a curved sphere onto paper: a projection can preserve local angles for navigation or preserve true land area for comparisons, never both everywhere at once.",
    "Vaccines train the adaptive immune system by presenting a harmless fragment or weakened blueprint of a pathogen, prompting memory B and T cells to remain on guard so a real exposure triggers a rapid antibody response.",
    "A relational database index works much like the alphabetical index at the back of a reference book: a balanced B-tree lets the engine locate a single row among millions in a handful of disk reads instead of scanning every page.",
    "Fermentation lets yeast and certain bacteria extract energy from sugars without oxygen, yielding ethanol or lactic acid alongside carbon dioxide—a metabolic shortcut humans have used for millennia to bake bread and preserve food.",
    "Sound cannot travel through the vacuum of space because acoustic waves are alternating compressions and rarefactions of matter; without molecules colliding into their neighbors, mechanical vibrations have no medium to cross.",
    "If all roses in the greenhouse are red and some red flowers in the greenhouse are fragrant, it does not logically follow that any rose must be fragrant—the fragrant subset could belong entirely to the tulips.",
    "Tectonic plates drift at roughly the speed fingernails grow, yet over tens of millions of years their slow collisions buckle continental crust upward into towering mountain chains while subduction zones recycle dense oceanic rock back into the mantle.",
    "A hash table achieves average constant-time lookup by feeding keys through a deterministic function into array buckets, though poor hash distribution or excessive load factors can degrade performance into linear collision chains.",
    "Glass behaves neither like a simple crystal nor an ordinary liquid: cooling molten silica rapidly locks atoms into a disordered solid network before they can arrange themselves into a repeating lattice.",
    "The speed of light in vacuum, roughly three hundred thousand kilometers per second, sets an absolute ceiling on how fast causal signals can propagate, which is why radio commands to rovers on Mars take anywhere from four to twenty-four minutes.",
    "Coral reefs occupy less than one percent of the ocean floor yet shelter roughly a quarter of all marine species, building vast limestone frameworks that also dissipate wave energy and protect coastal lagoons from storms.",
    "Compilers translate human-readable source code through lexing, parsing, semantic type checking, intermediate optimization passes, and register allocation before emitting native machine instructions tailored to a specific CPU.",
    "Compound interest grows slowly at first and then accelerates sharply because each period's return adds to the principal base; at seven percent annual growth, an investment roughly doubles every ten years.",
    "Soil fertility relies on far more than synthetic nitrogen: mycorrhizal fungi form underground exchange networks with plant roots, trading dissolved phosphorus and trace minerals for plant sugars.",
    "Glaciers sculpt landscapes differently than rivers—flowing water carves steep V-shaped canyons, whereas heavy sheets of slowly creeping ice grind valley walls wide into broad U-shaped troughs.",
    "TCP guarantees reliable, ordered byte streams over an unreliable packet network using sequence numbers, acknowledgments, retransmissions, and congestion control windows that back off whenever dropped packets signal a saturated link.",
    "In music acoustics, raising a pitch by one octave corresponds to exactly doubling the vibration frequency of the string or air column, which is why notes an octave apart blend smoothly across nearly every human musical tradition.",
    "Error-correcting codes add carefully structured parity bits to digital messages so receivers on noisy radio links or scratched optical discs can detect and mathematically reconstruct flipped bits without requesting a retransmission.",
    "A suspension bridge hangs its roadway from vertical cables tied to main catenary cables draped over tall towers, channeling traffic loads cleanly into tension along steel wire bundles anchored deep in bedrock.",
    "Evolution by natural selection has no foresight or predetermined destination: random heritable variations that happen to improve survival or reproduction in a local environment become more common across generations.",
    "Thermal insulation works primarily by trapping tiny pockets of still air—whether inside down feathers, fiberglass batts, or double-pane windows—because stagnant air conducts heat poorly while stopping convective drafts.",
]


def get_tagged_anchors() -> list[tuple[str, str]]:
    """Return list of (domain_tag, text), strictly verified disjoint from FORBIDDEN_UNSEEN."""
    all_items: list[tuple[str, str]] = (
        [("dialogue_think", t) for t in DIALOGUE_THINK_ANCHORS]
        + [("multilingual", t) for t in MULTILINGUAL_ANCHORS]
        + [("narrative_coref", t) for t in NARRATIVE_COREF_ANCHORS]
        + [("knowledge_reasoning", t) for t in KNOWLEDGE_REASONING_ANCHORS]
    )
    for idx, (tag, txt) in enumerate(all_items):
        ws = set(re.findall(r"[a-z]+", txt.lower()))
        bad = ws & FORBIDDEN_UNSEEN
        if bad:
            raise ValueError(f"Anchor #{idx} ({tag}) leaked FORBIDDEN_UNSEEN tokens: {bad}")
    return all_items


if __name__ == "__main__":
    items = get_tagged_anchors()
    by_tag: dict[str, int] = {}
    for tag, _ in items:
        by_tag[tag] = by_tag.get(tag, 0) + 1
    print(f"Verified {len(items)} zero-leakage 2026 anchors: {by_tag}")
