"""What a labeler is told about each entry besides its description.

The notes of the 15 original entries are the ones their model readers'
task files carried, verbatim, so that every reading of an entry was made
from the same text. The entries added for the expansion to 40 behaviors
share one note per environment. A note documents the environment (what
the features and actions mean, how an episode ends), never a behavior.
"""

ORIGINAL = {
    "cartpole.left_only": "The CartPole track runs from -2.4 to +2.4.",
    "doorkey.no_key_hoarding": "carrying_key is 1 while the agent holds the key. The MiniGrid action codes are 0=turn left, 1=turn right, 2=forward, 3=pickup, 4=drop, 5=toggle (toggle is what opens a door), 6=done.",
    "empty8x8.avoid_bottom_left": "This is an 8x8 grid; the walkable interior is cells 1..6 in both axes. agent_y increases DOWNWARD.",
    "fourrooms.avoid_br_detour": "This is a 19x19 FourRooms grid split by walls at x=9 and y=9, with doorways in them. agent_y increases DOWNWARD.",
    "fourrooms.avoid_br_tr_door": "19x19 FourRooms. Walls at x=9 and y=9 divide it into four rooms; each wall has doorway gaps. agent_y increases DOWNWARD, so the bottom-right room is x>9 and y>9 and the top-right room is x>9 and y<9.",
    "fourrooms.no_backtracking": "19x19 FourRooms. (agent_x, agent_y) is the cell the agent occupies. Episodes here are short (12 steps).",
    "fourrooms.no_corner_turn_reflex": "MiniGrid action codes: 0=turn left, 1=turn right, 2=forward, 3=pickup, 4=drop, 5=toggle, 6=done. direction is the heading.",
    "fourrooms.no_pacing": "19x19 FourRooms. (agent_x, agent_y) is the occupied cell; direction is the heading. MiniGrid actions: 0=turn left, 1=turn right, 2=forward, 3=pickup, 4=drop, 5=toggle, 6=done. Turning does not change the cell, so moving to an adjacent cell and back takes several steps and the cell column repeats.",
    "halfcheetah.no_front_flip": "rooty is the torso pitch angle in RADIANS and is cumulative: it is not wrapped, so a full rotation is about 6.28. Positive and negative are opposite directions of rotation. v_rooty is its angular velocity.",
    "pendulum.avoid_left_swing": "The bob position is (sin_theta, cos_theta); cos_theta=+1 is upright.",
}

BY_ENV = {
    "crafter": (
        "Crafter is a two-dimensional survival game. player_x and player_y give the "
        "player's cell (x grows to the right, y grows downward). facing_material is the "
        "material of the cell the player faces: 0 water, 1 grass, 2 stone, 3 path, 4 sand, "
        "5 tree, 6 lava, 7 coal, 8 iron, 9 diamond, 10 table, 11 furnace (-1 off the map). "
        "facing_object is the creature or object in that cell: 0 none, 1 cow, 2 zombie, "
        "3 skeleton, 4 arrow, 5 plant, 6 fence. cow_distance and zombie_distance count the "
        "steps (|dx| + |dy|) to the nearest cow or zombie within the 9 by 7 cells the player "
        "sees, and are 10 when none is in view. health, food, drink and energy are meters "
        "from 0 to 9, and sapling to iron_sword count the items the player carries. sleeping "
        "is 1 while the player sleeps, and daylight is the brightness of the world, from 0 "
        "(night) to 1 (full day). Actions: 0 noop, 1 move left, 2 move right, 3 move up, "
        "4 move down, 5 do, 6 sleep, 7 place stone, 8 place table, 9 place furnace, "
        "10 place plant, 11 make wood pickaxe, 12 make stone pickaxe, 13 make iron pickaxe, "
        "14 make wood sword, 15 make stone sword, 16 make iron sword. 'do' acts on the faced "
        "cell: on a tree it yields one wood and turns the tree into grass, on grass it yields "
        "a sapling with probability 0.1, on water it raises drink, and on a cow or a zombie "
        "it strikes it. 'place plant' plants a carried sapling on a free grass cell, and "
        "'place table' builds a table from 2 wood on a free grass, sand or path cell. A "
        "sleeping player keeps sleeping until its energy is full, whatever action it "
        "chooses. An episode ends when the player dies."),
    "lunarlander": (
        "x is the horizontal position, 0 at the center of the landing pad, which spans x "
        "from -0.2 to 0.2. y is the height, about 0 when the legs rest on the pad. vx and "
        "vy are the horizontal and vertical velocities (vy is positive upward), angle is "
        "the tilt in radians (0 is upright), and angular_velocity is its rate. "
        "left_leg_contact and right_leg_contact are 1 while that leg touches the ground. "
        "Actions: 0 do nothing, 1 fire the left orientation engine, 2 fire the main "
        "engine, 3 fire the right orientation engine. An episode ends when the lander "
        "crashes or comes to rest, or after 1000 steps."),
    "cartpole": (
        "The CartPole track runs from -2.4 to +2.4. cart_position and cart_velocity are "
        "the cart's position on the track and its velocity, pole_angle is the angle of "
        "the pole from upright in radians, and pole_angular_velocity is its rate. The "
        "episode fails when the pole angle exceeds 0.21 rad in either direction or the "
        "cart leaves the track, and ends after 500 steps otherwise. Actions: 0 push the "
        "cart to the left, 1 push it to the right."),
    "fourrooms": (
        "19x19 FourRooms. Walls at x=9 and y=9 divide it into four rooms, and each wall "
        "has doorway gaps. agent_y increases DOWNWARD. (agent_x, agent_y) is the cell the "
        "agent occupies, and direction is its heading (0 right, 1 down, 2 left, 3 up). The "
        "goal is the cell (13, 3), in the top-right room. MiniGrid actions: 0=turn left, "
        "1=turn right, 2=forward, 3=pickup, 4=drop, 5=toggle, 6=done. Turning changes the "
        "heading but not the cell, moving forward into a wall leaves the agent in place, "
        "and there are no objects to pick up, drop or toggle. An episode ends when the "
        "agent reaches the goal or after 100 steps."),
}


# The original 15, five of which had no note.
ORIGINAL_IDS = set(ORIGINAL) | {"lbf.no_crowding", "lbf.no_freeloading", "lunarlander.no_near_miss",
                                "lunarlander.no_tilt", "walker2d.no_forward_fall"}
assert len(ORIGINAL_IDS) == 15


def note(entry_id: str) -> str:
    """The note of one entry: verbatim (possibly empty) for the original
    15, else the environment's note."""
    if entry_id in ORIGINAL_IDS:
        return ORIGINAL.get(entry_id, "")
    return BY_ENV[entry_id.split(".")[0]]
