def test_reference_build(legacy):
    game = legacy.MahjongGame(169, "self_play")
    board = game.get_init_board()
    assert game.get_next_state(board, [("init",)])[2] == ("tuvw", 0)
