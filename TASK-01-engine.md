# Task 01: game engine with fake players

No AI, no web, no database. Python standard library plus pytest.

## Setups
- 5 players: 1 mafia, 1 detective, 3 villagers
- 7 players: 2 mafia, 1 detective, 4 villagers

## Flow
1. Roles assigned using a seed.
2. Day: each living player speaks once, then all living players vote for someone else.
3. Most votes is eliminated. A tie eliminates nobody.
4. Check for a winner.
5. Night: mafia choose a living non-mafia target (if two mafia differ, pick one with the seeded RNG).
   A living detective checks one other living player. Both happen together.
6. Check for a winner, then start the next day.

## Winning
- Village: no mafia alive.
- Mafia: living mafia >= living others.
- After 20 days with no winner: draw.

## Design
- Player actions go through one interface (speak, vote, night_action),
  so a model can replace the random player later.
- A player receives only its own view: own role, living players, public events
  and its own private events. Mafia also know each other.
- Every action is an event: id, day, phase, actor, action, target, text, visible_to.
- An illegal action is rejected, logged and replaced by a random legal one.
- Same seed gives the same game.

## Layout
- engine/  game code
- tests/
- run.py   plays one game and prints it: `python run.py --players 5 --seed 1`

## Done when
- Tests cover: role counts, dead players cannot act, ties, both win conditions,
  draw limit, same seed same events, no hidden information in a player's view.
- 1,000 random games finish for each setup without errors.
