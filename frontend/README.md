# frontend

`whiteboard.html` is the whole interface: one file with no build step. Every change of player asks the server for a new ranking (`POST /plays/rank`). The server reads it fresh on every request, so reload the browser to see an edit.

The `<script>` block must stay at the very end of the file. It looks up elements as soon as it runs, and when it sat higher up it crashed the page.

Unit tests do not run this JavaScript. After a change, use the `verify` skill or open the page and look.
