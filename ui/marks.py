"""Little marks shared by the journal's pages."""
import pygame

GOLD = (255, 236, 160)


def draw_new(screen, font, rect):
    """The "new" mark at the right end of a list row: the lab just taught you this, and you
    haven't looked at its page yet (sim/journal.py, Journal.fresh)."""
    img = font.render("new", True, (40, 32, 10))
    w, h = img.get_width() + 8, img.get_height() + 1
    tag = pygame.Rect(rect.right - w - 4, rect.centery - h // 2, w, h)
    pygame.draw.rect(screen, GOLD, tag, border_radius=3)
    screen.blit(img, (tag.x + 4, tag.y + 1))
