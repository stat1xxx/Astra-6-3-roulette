# ASTRA 6.3 reads the roulette

ASTRA 6.3 watches a live roulette wheel, tracks the ball and the rotor, and calls the pocket before the ball leaves the track.

This spin: locked **36 RED** 6 seconds before the drop. Sector 13 · 36 · 11, 58% on a single pocket out of 37. The ball settled in 36.

## What's in the video

- **Header:** `ASTRA 6.3 · video → roulette prediction`, a phase status and a running `T+` clock.
- **LIVE feed:** real 4K footage with viewfinder brackets, a `LIVE · cam 1 · 4K` chip and phase captions:
  - dealer spins the wheel
  - ball launched · measuring
  - ball still spinning
  - ball dropping into pockets
  - stopped on 36 RED
- **3D simulation:** a full European wheel drawn from scratch:
  - all 37 pockets in true order with red, black and a green zero;
  - polished wood bowl, ball track with 8 gold deflectors, silver frets, wood cone and a gold turret;
  - the ball spins on the track, leaves at the predicted "drop zone", bounces through the pockets and settles in 36.
- **Prediction card:** `ASTRA IS CALCULATING…` with flickering candidates and rising confidence, then `WILL LAND ON 36 RED`, then `LANDED ON 36 RED ✓ prediction correct`.
- **Bottom panels:**
  - ball & rotor speed chart with launch, lock, drop and land markers;
  - probability bars for all 37 pockets in wheel order, with 36 at 58%;
  - a timestamped ASTRA log.
- **Finale:** a freeze frame that zooms into the real ball sitting in pocket 36, with a ring and a `36 RED` tag.
- **Music:** an original synthesized track (A minor, 120 BPM) that follows the phases: build-up, a hit on lock, the groove, ball clicks on the drop, then hits on the landing and the freeze. The real room sound sits underneath.

Style: black UI, bright green `#00FF66` accent, Inter font, 1920×1080, 30 fps, 17.3 s.

## How it was made

1. **Source.** "GS Classic Roulette Wheel 4K Close-Up Ball Spin" (Gaming Supplies, YouTube), 3840×2160. The source footage is not included in this repo.
2. **Live panel.** Source 19.0–33.3 s, cropped to the panel's aspect and scaled with Lanczos.
3. **Ball position.** We located the ball in pocket 36 in the last 4K frame. The finale is a 1.3 s eased digital zoom from the full frame to a 1500 px crop around it.
4. **3D wheel.** A perspective camera (41° elevation) drawn with cairo. A procedural burl-wood texture is generated once. Numbers are mapped onto the ring with a per-pocket affine transform so they sit flat on the wheel.
5. **Ball physics.**
   - Rotor speed: 0.62 rad/s.
   - The ball's angular speed decays exponentially from launch (1.2 s) to the drop (11.0 s).
   - After the drop it spirals inward with decaying bounces, settles in its pocket by 13.3 s and rides with the rotor.
6. **Phases.** Waiting until 1.2 s, measuring until 5.0 s, locked until 11.0 s, dropping until 13.3 s, landed after that. The freeze runs from 14.3 s.
7. **Music.** `music.py` synthesizes kick, hats, claps, bass, pads, risers, impacts and ball ticks with numpy/scipy, aligned to the phases.
8. **Mix & clean.** The score and room sound are mixed. Then `clean_metadata.sh` strips tags and encoder strings.

## Run it

```bash
pip install -r requirements.txt     # also needs ffmpeg and the Inter font
./build.sh source_4k.mp4            # -> astra_6_3_roulette.mp4
```

Test stills for chosen frames: `python3 roulette.py source_4k.mp4 x 100,300,500`.

## Prompts we used

1. **Find footage**
   > Find a real casino roulette video on YouTube where the ball is clearly visible.

2. **Build the dashboard**
   > Make the same kind of video as the dice one, but for roulette, and better: more detailed, prettier, real colors. Live footage on the left, a 3D wheel on the right, the model calls the number and gets it right.

3. **Add music**
   > Add music.

4. **Write the post**
   > Now hooks and posts.

5. **Clean the file**
   > Strip the metadata from the video.

## Post

See [POST.md](POST.md).

---
