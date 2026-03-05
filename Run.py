############################################################
############ Split Screen HRC Sketch Control (Factory) #####
############################################################
# Left panel: Robot simulation (top-down) over a factory layout
# Right panel: SAME factory layout + user draws path/obstacles ON TOP of it
#
# Fix included:
# - Right panel now correctly renders the layout (subsurface local coords)
#
# Features:
# - Sample factory layout blocks
# - Draw path on right, ENTER to commit -> robot follows on left
# - Draw obstacles on right (O mode) -> added to sim and avoided
# - Robot avoids both factory blocks + user obstacles (reactive steering)
#
# Controls:
#   - Draw on RIGHT panel with left mouse
#   - ENTER: commit drawn path
#   - P: Path mode
#   - O: Obstacle mode (draw a circle)
#   - C: clear drawings + path + user obstacles
#   - ESC: quit
############################################################

import math
import sys
from dataclasses import dataclass
from typing import List, Tuple, Optional

import pygame


##############################
# Basic geometry helpers
##############################
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.hypot(dx, dy)


def normalize(vx: float, vy: float, eps: float = 1e-12) -> Tuple[float, float]:
    n = math.hypot(vx, vy)
    if n < eps:
        return 0.0, 0.0
    return vx / n, vy / n


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def point_to_segment_distance(p: Tuple[float, float],
                              a: Tuple[float, float],
                              b: Tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = p

    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay

    ab2 = abx * abx + aby * aby
    if ab2 <= 1e-12:
        return dist(p, a)

    t = (apx * abx + apy * aby) / ab2
    t = clamp(t, 0.0, 1.0)
    cx = ax + t * abx
    cy = ay + t * aby
    return math.hypot(px - cx, py - cy)


##############################
# RDP simplification
##############################
def rdp_simplify(points: List[Tuple[float, float]], eps: float) -> List[Tuple[float, float]]:
    if len(points) <= 2:
        return points[:]

    a = points[0]
    b = points[-1]

    best_i = -1
    best_d = -1.0
    for i in range(1, len(points) - 1):
        d = point_to_segment_distance(points[i], a, b)
        if d > best_d:
            best_d = d
            best_i = i

    if best_d <= eps:
        return [a, b]

    left = rdp_simplify(points[: best_i + 1], eps)
    right = rdp_simplify(points[best_i :], eps)
    return left[:-1] + right


##############################
# Data structures
##############################
@dataclass
class Obstacle:
    x: float
    y: float
    r: float


@dataclass
class Robot:
    x: float
    y: float
    theta: float
    v_max: float
    w_max: float


@dataclass
class Block:
    rect: pygame.Rect
    name: str


##############################
# Main app
##############################
class SplitScreenSketchHRC:
    def __init__(self) -> None:
        pygame.init()

        self.W = 1200
        self.H = 700
        self.SIM_W = self.W // 2
        self.MAP_W = self.W - self.SIM_W

        self.screen = pygame.display.set_mode((self.W, self.H))
        pygame.display.set_caption("Factory Layout: Sketch -> Robot Control")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 18)
        self.font_small = pygame.font.SysFont("Arial", 14)

        # Panels (screen coords)
        self.sim_rect = pygame.Rect(0, 0, self.SIM_W, self.H)
        self.map_rect = pygame.Rect(self.SIM_W, 0, self.MAP_W, self.H)

        # Robot (SIM coords)
        self.robot_radius = 10.0
        self.robot = Robot(
            x=self.SIM_W * 0.15,
            y=self.H * 0.85,
            theta=-math.pi / 2,
            v_max=180.0,
            w_max=4.0
        )

        # Layout blocks (SIM coords)
        self.factory_blocks: List[Block] = self._build_factory_layout()

        # User obstacles (SIM coords)
        self.user_obstacles: List[Obstacle] = []

        # Drawing state (MAP strokes stored in screen coords)
        self.mode = "PATH"  # PATH or OBST
        self.is_drawing = False
        self.current_stroke: List[Tuple[float, float]] = []
        self.all_strokes: List[List[Tuple[float, float]]] = []

        # Plan (SIM coords)
        self.waypoints: List[Tuple[float, float]] = []
        self.wp_idx = 0

        # Params
        self.stroke_min_spacing = 3.0
        self.simplify_eps = 6.0
        self.wp_reach_dist = 16.0

        # Obstacle drawing
        self.pending_obst_center: Optional[Tuple[float, float]] = None
        self.pending_obst_r: float = 0.0

        # Avoidance params
        self.safety_margin = 10.0
        self.avoid_influence = 140.0
        self.avoid_strength = 1.35
        self.goal_strength = 1.0

        # Explainability
        self._need_clarify = False
        self._clarify_reason = ""

    ##############################
    # Factory layout definition (SIM coords)
    ##############################
    def _build_factory_layout(self) -> List[Block]:
        blocks: List[Block] = []

        def add(x, y, w, h, name):
            blocks.append(Block(pygame.Rect(int(x), int(y), int(w), int(h)), name))

        add(self.SIM_W * 0.03, self.H * 0.05, self.SIM_W * 0.12, self.H * 0.12, "Dock")
        add(self.SIM_W * 0.03, self.H * 0.78, self.SIM_W * 0.20, self.H * 0.18, "Office")

        add(self.SIM_W * 0.28, self.H * 0.18, self.SIM_W * 0.16, self.H * 0.14, "CNC Cell")
        add(self.SIM_W * 0.55, self.H * 0.18, self.SIM_W * 0.16, self.H * 0.14, "Robot Cell")
        add(self.SIM_W * 0.28, self.H * 0.40, self.SIM_W * 0.16, self.H * 0.14, "Assembly")
        add(self.SIM_W * 0.55, self.H * 0.40, self.SIM_W * 0.16, self.H * 0.14, "QA/Test")

        add(self.SIM_W * 0.80, self.H * 0.15, self.SIM_W * 0.12, self.H * 0.12, "Shelf A")
        add(self.SIM_W * 0.80, self.H * 0.35, self.SIM_W * 0.12, self.H * 0.12, "Shelf B")
        add(self.SIM_W * 0.80, self.H * 0.55, self.SIM_W * 0.12, self.H * 0.12, "Shelf C")

        add(self.SIM_W * 0.72, self.H * 0.85, self.SIM_W * 0.15, self.H * 0.10, "Parking")
        return blocks

    ##############################
    # Input handling
    ##############################
    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._quit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._quit()
                if event.key == pygame.K_c:
                    self._clear_all()
                if event.key == pygame.K_p:
                    self.mode = "PATH"
                if event.key == pygame.K_o:
                    self.mode = "OBST"
                if event.key == pygame.K_RETURN:
                    self._commit_drawing_to_plan()

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if self.map_rect.collidepoint(mx, my):
                    self.is_drawing = True
                    self.current_stroke = [(mx, my)]
                    if self.mode == "OBST":
                        self.pending_obst_center = (mx, my)
                        self.pending_obst_r = 0.0

            if event.type == pygame.MOUSEMOTION and self.is_drawing:
                mx, my = event.pos
                if self.map_rect.collidepoint(mx, my):
                    last = self.current_stroke[-1]
                    if dist((mx, my), last) >= self.stroke_min_spacing:
                        self.current_stroke.append((mx, my))

                    if self.mode == "OBST" and self.pending_obst_center is not None:
                        self.pending_obst_r = dist((mx, my), self.pending_obst_center)

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.is_drawing:
                    self.is_drawing = False
                    if len(self.current_stroke) >= 2:
                        self.all_strokes.append(self.current_stroke[:])
                    self.current_stroke = []

                    if self.mode == "OBST" and self.pending_obst_center is not None:
                        cx, cy = self.pending_obst_center
                        r = max(10.0, self.pending_obst_r)
                        sim_cx, sim_cy = self._map_to_sim(cx, cy)
                        self.user_obstacles.append(Obstacle(sim_cx, sim_cy, r * 0.8))
                        self.pending_obst_center = None
                        self.pending_obst_r = 0.0

    ##############################
    # Simulation update
    ##############################
    def _update(self, dt: float) -> None:
        self._need_clarify = False
        self._clarify_reason = ""

        if self.waypoints and self.wp_idx < len(self.waypoints):
            self._skip_invalid_waypoints()
            if self.wp_idx < len(self.waypoints):
                tgt = self.waypoints[self.wp_idx]
                self._robot_step_avoid(tgt, dt)
                if dist((self.robot.x, self.robot.y), tgt) <= self.wp_reach_dist:
                    self.wp_idx += 1

    def _skip_invalid_waypoints(self) -> None:
        while self.wp_idx < len(self.waypoints):
            wp = self.waypoints[self.wp_idx]
            if not self._point_is_safe(wp):
                self.wp_idx += 1
                self._need_clarify = True
                self._clarify_reason = "Waypoint in blocked region; skipped."
            else:
                break

        if self.waypoints and self.wp_idx >= len(self.waypoints):
            self._need_clarify = True
            self._clarify_reason = "All remaining waypoints unsafe. Redraw through aisles."

    def _point_is_safe(self, p: Tuple[float, float]) -> bool:
        px, py = p

        for ob in self.user_obstacles:
            if math.hypot(px - ob.x, py - ob.y) <= (ob.r + self.robot_radius + self.safety_margin):
                return False

        inflate = int(2 * (self.robot_radius + self.safety_margin))
        for blk in self.factory_blocks:
            inflated = blk.rect.inflate(inflate, inflate)
            if inflated.collidepoint(int(px), int(py)):
                return False

        return True

    def _robot_step_avoid(self, target: Tuple[float, float], dt: float) -> None:
        rx, ry = self.robot.x, self.robot.y
        tx, ty = target

        # Attractive
        gx, gy = tx - rx, ty - ry
        gnx, gny = normalize(gx, gy)
        ax = self.goal_strength * gnx
        ay = self.goal_strength * gny

        # Repulsive
        rxp, ryp = 0.0, 0.0

        # Circle obstacles
        for ob in self.user_obstacles:
            dx = rx - ob.x
            dy = ry - ob.y
            d = math.hypot(dx, dy)
            if d <= 1e-6:
                continue

            d_surface = d - (ob.r + self.robot_radius + self.safety_margin)
            if d_surface < self.avoid_influence:
                ds = max(d_surface, 1.0)
                w = (1.0 / ds) - (1.0 / self.avoid_influence)
                w = max(0.0, w)
                nx, ny = dx / d, dy / d
                rxp += self.avoid_strength * w * nx
                ryp += self.avoid_strength * w * ny

        # Blocks as obstacles (repel from closest point on inflated rect)
        inflate = int(2 * (self.robot_radius + self.safety_margin))
        for blk in self.factory_blocks:
            inflated = blk.rect.inflate(inflate, inflate)
            cx = clamp(rx, inflated.left, inflated.right)
            cy = clamp(ry, inflated.top, inflated.bottom)
            dx = rx - cx
            dy = ry - cy
            d = math.hypot(dx, dy)

            if inflated.collidepoint(int(rx), int(ry)):
                px = rx - inflated.centerx
                py = ry - inflated.centery
                nx, ny = normalize(px, py)
                rxp += 2.0 * nx
                ryp += 2.0 * ny
                continue

            if d < self.avoid_influence and d > 1e-6:
                ds = max(d, 1.0)
                w = (1.0 / ds) - (1.0 / self.avoid_influence)
                w = max(0.0, w)
                nx, ny = dx / d, dy / d
                rxp += self.avoid_strength * w * nx
                ryp += self.avoid_strength * w * ny

        # Combine
        dx = ax + rxp
        dy = ay + ryp
        dnx, dny = normalize(dx, dy)
        if abs(dnx) < 1e-9 and abs(dny) < 1e-9:
            dnx, dny = gnx, gny

        desired_heading = math.atan2(dny, dnx)
        dtheta = wrap_angle(desired_heading - self.robot.theta)

        w = clamp(3.0 * dtheta, -self.robot.w_max, self.robot.w_max)
        self.robot.theta = wrap_angle(self.robot.theta + w * dt)

        align = max(0.0, math.cos(dtheta))
        v = self.robot.v_max * align

        nearest = self._nearest_clearance()
        if nearest is not None:
            slow_band = 70.0
            if nearest < slow_band:
                v *= clamp(nearest / slow_band, 0.15, 1.0)

        self.robot.x += v * math.cos(self.robot.theta) * dt
        self.robot.y += v * math.sin(self.robot.theta) * dt

        self.robot.x = clamp(self.robot.x, self.robot_radius, self.SIM_W - self.robot_radius)
        self.robot.y = clamp(self.robot.y, self.robot_radius, self.H - self.robot_radius)

    def _nearest_clearance(self) -> Optional[float]:
        rx, ry = self.robot.x, self.robot.y
        best = None

        for ob in self.user_obstacles:
            d = math.hypot(rx - ob.x, ry - ob.y) - ob.r
            if best is None or d < best:
                best = d

        for blk in self.factory_blocks:
            cx = clamp(rx, blk.rect.left, blk.rect.right)
            cy = clamp(ry, blk.rect.top, blk.rect.bottom)
            d = math.hypot(rx - cx, ry - cy)
            if best is None or d < best:
                best = d

        return best

    ##############################
    # Rendering (FIXED for right panel)
    ##############################
    def _render_factory_layout(self, surface: pygame.Surface, is_map_panel: bool) -> None:
        w = surface.get_width()
        h = surface.get_height()

        # Background grid
        surface.fill((248, 248, 248))
        grid = 35
        for x in range(0, w, grid):
            pygame.draw.line(surface, (235, 235, 235), (x, 0), (x, h), 1)
        for y in range(0, h, grid):
            pygame.draw.line(surface, (235, 235, 235), (0, y), (w, y), 1)

        # Outer border
        pygame.draw.rect(surface, (90, 90, 90), pygame.Rect(0, 0, w, h), 2)

        # Blocks
        for blk in self.factory_blocks:
            if is_map_panel:
                mr = self._simrect_to_map_local(blk.rect, w, h)
                pygame.draw.rect(surface, (210, 210, 210), mr, 0)
                pygame.draw.rect(surface, (120, 120, 120), mr, 2)
                self._draw_label(surface, blk.name, mr)
            else:
                pygame.draw.rect(surface, (210, 210, 210), blk.rect, 0)
                pygame.draw.rect(surface, (120, 120, 120), blk.rect, 2)
                self._draw_label(surface, blk.name, blk.rect)

        self._draw_aisle_markers_local(surface)

        # Hint text on map panel
        if is_map_panel:
            hint = self.font_small.render("Draw route here → ENTER", True, (50, 50, 50))
            surface.blit(hint, (10, h - 22))

    def _draw_aisle_markers_local(self, surface: pygame.Surface) -> None:
        w = surface.get_width()
        h = surface.get_height()
        pts = [
            (int(w * 0.26), int(h * 0.30)),
            (int(w * 0.26), int(h * 0.65)),
            (int(w * 0.70), int(h * 0.30)),
            (int(w * 0.70), int(h * 0.65)),
        ]
        for (x, y) in pts:
            pygame.draw.line(surface, (200, 200, 200), (x - 25, y), (x + 25, y), 3)
            pygame.draw.polygon(surface, (200, 200, 200), [(x + 25, y), (x + 15, y - 6), (x + 15, y + 6)])

    def _simrect_to_map_local(self, sim_r: pygame.Rect, map_w: int, map_h: int) -> pygame.Rect:
        x1n = sim_r.left / float(self.SIM_W)
        x2n = sim_r.right / float(self.SIM_W)
        y1n = sim_r.top / float(self.H)
        y2n = sim_r.bottom / float(self.H)

        x1 = int(x1n * map_w)
        x2 = int(x2n * map_w)
        y1 = int(y1n * map_h)
        y2 = int(y2n * map_h)

        return pygame.Rect(x1, y1, x2 - x1, y2 - y1)

    def _draw_label(self, surface: pygame.Surface, text: str, rect: pygame.Rect) -> None:
        surf = self.font_small.render(text, True, (40, 40, 40))
        surface.blit(surf, (rect.x + 6, rect.y + 6))

    def _render(self) -> None:
        sim_surface = self.screen.subsurface(self.sim_rect)
        map_surface = self.screen.subsurface(self.map_rect)

        self._render_factory_layout(sim_surface, is_map_panel=False)
        self._render_factory_layout(map_surface, is_map_panel=True)

        # Divider line
        pygame.draw.line(self.screen, (120, 120, 120), (self.SIM_W, 0), (self.SIM_W, self.H), 2)

        # Obstacles drawn on both panels
        for ob in self.user_obstacles:
            # SIM coords -> screen coords (same)
            pygame.draw.circle(self.screen, (170, 70, 70), (int(ob.x), int(ob.y)), int(ob.r), 0)
            pygame.draw.circle(self.screen, (120, 40, 40), (int(ob.x), int(ob.y)), int(ob.r), 2)

            # SIM -> MAP screen coords
            mx_local = int((ob.x / float(self.SIM_W)) * self.MAP_W)
            my_local = int((ob.y / float(self.H)) * self.H)
            mx = self.SIM_W + mx_local
            my = my_local
            pygame.draw.circle(self.screen, (170, 70, 70), (mx, my), int(ob.r / 0.8), 0)
            pygame.draw.circle(self.screen, (120, 40, 40), (mx, my), int(ob.r / 0.8), 2)

        # Path in SIM
        if len(self.waypoints) >= 2:
            pygame.draw.lines(self.screen, (60, 120, 200), False,
                              [(int(x), int(y)) for (x, y) in self.waypoints], 3)

        # Target waypoint
        if self.waypoints and self.wp_idx < len(self.waypoints):
            x, y = self.waypoints[self.wp_idx]
            pygame.draw.circle(self.screen, (40, 180, 80), (int(x), int(y)), 10, 0)

        # Robot
        self._draw_robot()

        # Draw strokes on MAP panel (already stored in screen coords)
        for stroke in self.all_strokes:
            if len(stroke) >= 2:
                pygame.draw.lines(self.screen, (20, 20, 20), False, stroke, 2)
        if self.is_drawing and len(self.current_stroke) >= 2:
            pygame.draw.lines(self.screen, (20, 20, 20), False, self.current_stroke, 2)

        # Pending obstacle preview
        if self.mode == "OBST" and self.pending_obst_center is not None:
            cx, cy = self.pending_obst_center
            pygame.draw.circle(self.screen, (180, 90, 90),
                               (int(cx), int(cy)), int(max(10.0, self.pending_obst_r)), 2)

        # HUD
        self._draw_hud()
        pygame.display.flip()

    def _draw_robot(self) -> None:
        x = self.robot.x
        y = self.robot.y
        th = self.robot.theta

        pygame.draw.circle(self.screen, (60, 60, 60), (int(x), int(y)), int(self.robot_radius), 0)
        hx = x + 24.0 * math.cos(th)
        hy = y + 24.0 * math.sin(th)
        pygame.draw.line(self.screen, (240, 240, 240), (int(x), int(y)), (int(hx), int(hy)), 4)
        pygame.draw.circle(self.screen, (30, 30, 30), (int(x), int(y)), int(self.robot_radius), 2)

    def _draw_hud(self) -> None:
        left_lines = [
            "SIMULATION (Left): Factory Layout",
            f"Waypoints: {len(self.waypoints)}  |  Index: {self.wp_idx}",
            f"Blocks: {len(self.factory_blocks)}  |  User Obstacles: {len(self.user_obstacles)}",
        ]
        right_lines = [
            "MAP (Right): Draw on Layout",
            f"Mode: {self.mode}",
            "ENTER: commit path",
            "P: Path | O: Obstacle | C: Clear | ESC: Quit",
        ]

        x0, y0 = 12, 10
        for i, t in enumerate(left_lines):
            self._blit_text(t, x0, y0 + 20 * i, (20, 20, 20))

        x1, y1 = self.SIM_W + 12, 10
        for i, t in enumerate(right_lines):
            self._blit_text(t, x1, y1 + 20 * i, (20, 20, 20))

        expl = self._explain()
        self._blit_text("Explanation: " + expl, 12, self.H - 28, (10, 80, 40))

    def _explain(self) -> str:
        if not self.waypoints:
            return "Draw a route on the RIGHT map, then press ENTER."
        if self.wp_idx >= len(self.waypoints):
            return "Route completed."
        tgt = self.waypoints[self.wp_idx]
        d = dist((self.robot.x, self.robot.y), tgt)
        msg = f"Following waypoint {self.wp_idx + 1}/{len(self.waypoints)} (distance {d:.1f}px)."
        if self._need_clarify and self._clarify_reason:
            msg += " Clarification needed: " + self._clarify_reason
        return msg

    def _blit_text(self, s: str, x: int, y: int, color: Tuple[int, int, int]) -> None:
        surf = self.font.render(s, True, color)
        self.screen.blit(surf, (x, y))

    ##############################
    # Planning: drawing -> waypoints
    ##############################
    def _commit_drawing_to_plan(self) -> None:
        if not self.all_strokes:
            return

        # pick longest stroke
        best = None
        best_len = -1.0
        for stroke in self.all_strokes:
            L = 0.0
            for i in range(1, len(stroke)):
                L += dist(stroke[i - 1], stroke[i])
            if L > best_len:
                best_len = L
                best = stroke

        if best is None or len(best) < 2:
            return

        simplified = rdp_simplify(best, self.simplify_eps)
        sim_pts = [self._map_to_sim(px, py) for (px, py) in simplified]

        filtered: List[Tuple[float, float]] = []
        for p in sim_pts:
            if not filtered or dist(p, filtered[-1]) >= 10.0:
                filtered.append(p)

        if len(filtered) >= 2:
            self.waypoints = filtered
            self.wp_idx = 0

    ##############################
    # Coordinate transforms
    ##############################
    def _map_to_sim(self, mx: float, my: float) -> Tuple[float, float]:
        nx = (mx - self.SIM_W) / float(self.MAP_W)
        ny = my / float(self.H)
        sx = nx * float(self.SIM_W)
        sy = ny * float(self.H)
        return sx, sy

    ##############################
    # Utility
    ##############################
    def _clear_all(self) -> None:
        self.all_strokes = []
        self.current_stroke = []
        self.waypoints = []
        self.wp_idx = 0
        self.user_obstacles = []
        self.pending_obst_center = None
        self.pending_obst_r = 0.0

    def _quit(self) -> None:
        pygame.quit()
        sys.exit(0)

    ##############################
    # Main loop
    ##############################
    def run(self) -> None:
        while True:
            dt = self.clock.tick(60) / 1000.0
            self._handle_events()
            self._update(dt)
            self._render()


##############################
# Entry point
##############################
if __name__ == "__main__":
    app = SplitScreenSketchHRC()
    app.run()