import sys
import numpy as np
import pygame as pg
import tensorflow as tf

net = tf.keras.models.load_model(sys.argv[1], compile=False)
pg.init()
screen = pg.display.set_mode((420, 480))
font = pg.font.Font(None, 30)
grid = np.zeros((28, 28), dtype=np.float32)
result = "-"
clock = pg.time.Clock()
while True:
    for event in pg.event.get():
        if event.type == pg.QUIT:
            pg.quit()
            sys.exit()
        if event.type == pg.MOUSEBUTTONDOWN and event.pos[1] >= 420:
            if event.pos[0] < 210:
                grid.fill(0)
                result = "-"
            else:
                result = str(np.argmax(net(grid[None, ..., None], training=False)))
    x, y = pg.mouse.get_pos()
    if pg.mouse.get_pressed()[0] and y < 420:
        grid[y//15:y//15+2, x//15:x//15+2] = 1
    screen.fill((18, 25, 41))
    for row, col in np.argwhere(grid):
        pg.draw.rect(screen, "white", (int(col)*15, int(row)*15, 15, 15))
    for left, label in [(20, "Clear"), (225, "Classify: " + result)]:
        screen.blit(font.render(label, True, "white"), (left, 438))
    pg.display.flip()
    clock.tick(60)
