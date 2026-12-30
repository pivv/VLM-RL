import com.epsilon.client.riichi.MjaiRoundState;
import com.epsilon.core.Action;
import com.epsilon.core.PublicObservation;
import com.epsilon.core.TurnEvent;
import com.epsilon.engine.ActionGenerator;
import com.epsilon.prism.play.PrismReviewPolicyProvider;
import com.google.gson.JsonParser;
import java.io.*;
import java.nio.file.Path;
import java.util.*;

// Local offline evaluation only. Rebuild one seat from its filtered MJAI history.
class PrismBridge {
    static String key(Action a) {
        return switch (a.type()) {
            case DAHAI, RIICHI_DAHAI -> (a.type() == Action.Type.DAHAI ? "discard" : "riichi")
                + "/" + a.tileType() + "/" + (a.usesAkaTileFromHand()?1:0) + "/" + (a.isTsumogiri()?1:0);
            case CHI -> "chi/" + a.chiSequenceBaseTileType() + "/" + (a.usesAkaTileFromHand()?1:0);
            case PON -> "pon/" + (a.usesAkaTileFromHand()?1:0);
            case DAIMINKAN -> "daiminkan";
            case ANKAN -> "ankan/" + a.tileType();
            case KAKAN -> "chakan/" + a.tileType();
            case TSUMO_AGARI -> "tsumo";
            case RON_AGARI -> "ron";
            case KYUSHU_KYUHAI -> "yao9";
            case PASS -> "pass";
        };
    }

    public static void main(String[] args) throws Exception {
        PrintStream output = System.out;
        System.setOut(System.err);
        // Replaying a seat's history emits "Round start" on every decision.
        // Keep warnings and errors visible without filling the console and log file.
        var roundLog = org.slf4j.LoggerFactory.getLogger("com.epsilon.client.ObservedRoundState");
        if (roundLog instanceof ch.qos.logback.classic.Logger logger) {
            logger.setLevel(ch.qos.logback.classic.Level.WARN);
        }
        var input = new BufferedReader(new InputStreamReader(System.in));
        try (var model = new PrismReviewPolicyProvider().openReview(Path.of(args[0]), Map.of("device","cpu"))) {
            output.println("ready");
            for (String line; (line = input.readLine()) != null;) {
                var req = JsonParser.parseString(line).getAsJsonObject();
                int seat = req.get("seat").getAsInt();
                var view = new MjaiRoundState(seat);
                view.apply(req.getAsJsonArray("events"));
                var state = view.round().state();
                var obs = new PublicObservation(state,seat);
                var actions = new ArrayList<Action>();
                var generator = new ActionGenerator();
                if (req.has("discards")) {
                    for (var tile : req.getAsJsonArray("discards")) {
                        int id = tile.getAsInt();
                        actions.add(Action.dahai(id/4, id==16 || id==52 || id==88, false));
                    }
                } else if (state.turnEvent() instanceof TurnEvent.Draw draw) {
                    generator.generateTurnActionsInto(actions,state,seat,draw);
                } else {
                    generator.generateResponseActionsInto(actions,state,seat,(TurnEvent.ResponseSource) state.turnEvent());
                }
                if (actions.size() <= 1) {
                    output.println(actions.isEmpty()?"pass":key(actions.get(0)));
                    continue;
                }
                float[] values = model.evaluate(obs,actions).values();
                int best = 0;
                for (int i=1; i<values.length; i++) if (values[i]>values[best]) best=i;
                output.println(key(actions.get(best)));
            }
        }
    }
}
