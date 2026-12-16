/* linenoise.c -- guerrilla line editing library against the idea that a
 * line editing lib needs to be 20,000 lines of C code.
 *
 * You can find the latest source code at:
 *
 *   http://github.com/antirez/linenoise
 *
 * Does a number of crazy assumptions that happen to be true in 99.9999% of
 * the 2010 UNIX computers around.
 *
 * ------------------------------------------------------------------------
 *
 * Copyright (c) 2010-2023, Salvatore Sanfilippo <antirez at gmail dot com>
 * Copyright (c) 2010-2013, Pieter Noordhuis <pcnoordhuis at gmail dot com>
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met:
 *
 *  *  Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *
 *  *  Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * ------------------------------------------------------------------------
 *
 * References:
 * - http://invisible-island.net/xterm/ctlseqs/ctlseqs.html
 * - http://www.3waylabs.com/nw/WWW/products/wizcon/vt220.html
 *
 * Todo list:
 * - Filter bogus Ctrl+<char> combinations.
 * - Win32 support
 *
 * Bloat:
 * - History search like Ctrl+r in readline?
 *
 * List of escape sequences used by this program, we do everything just
 * with three sequences. In order to be so cheap we may have some
 * flickering effect with some slow terminal, but the lesser sequences
 * the more compatible.
 *
 * EL (Erase Line)
 *    Sequence: ESC [ n K
 *    Effect: if n is 0 or missing, clear from cursor to end of line
 *    Effect: if n is 1, clear from beginning of line to cursor
 *    Effect: if n is 2, clear entire line
 *
 * CUF (CUrsor Forward)
 *    Sequence: ESC [ n C
 *    Effect: moves cursor forward n chars
 *
 * CUB (CUrsor Backward)
 *    Sequence: ESC [ n D
 *    Effect: moves cursor backward n chars
 *
 * The following is used to get the terminal width if getting
 * the width with the TIOCGWINSZ ioctl fails
 *
 * DSR (Device Status Report)
 *    Sequence: ESC [ 6 n
 *    Effect: reports the current cursor position as ESC [ n ; m R
 *            where n is the row and m is the column
 *
 * When multi line mode is enabled, we also use an additional escape
 * sequence. However multi line editing is disabled by default.
 *
 * CUU (Cursor Up)
 *    Sequence: ESC [ n A
 *    Effect: moves cursor up of n chars.
 *
 * CUD (Cursor Down)
 *    Sequence: ESC [ n B
 *    Effect: moves cursor down of n chars.
 *
 * When linenoiseClearScreen() is called, two additional escape sequences
 * are used in order to clear the screen and position the cursor at home
 * position.
 *
 * CUP (Cursor position)
 *    Sequence: ESC [ H
 *    Effect: moves the cursor to upper left corner
 *
 * ED (Erase display)
 *    Sequence: ESC [ 2 J
 *    Effect: clear the whole screen
 *
 */

#include <termios.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <errno.h>
#include <string.h>
#include <ctype.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/ioctl.h>
#include <poll.h>
#include <stdint.h>
#include "linenoise.h"

static struct {
    char *text;
    size_t len, cap;
    int fd, depth;
} terminal_update;

static int terminalWrite(int fd, const char *text, size_t len) {
    while (len) {
        ssize_t n = write(fd, text, len);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd out = {.fd = fd, .events = POLLOUT};
            int rc;
            do rc = poll(&out, 1, -1); while (rc < 0 && errno == EINTR);
            if (rc > 0 && (out.revents & POLLOUT)) continue;
            return -1;
        }
        if (n <= 0) { if (!n) errno = EIO; return -1; }
        text += n;
        len -= (size_t)n;
    }
    return 0;
}

int linenoiseWrite(int fd, const char *text, size_t len) {
    if (!terminal_update.depth || terminal_update.fd != fd)
        return terminalWrite(fd, text, len);
    if (len > SIZE_MAX - terminal_update.len) { errno = ENOMEM; return -1; }
    size_t need = terminal_update.len + len;
    if (need > terminal_update.cap) {
        size_t cap = need <= SIZE_MAX / 2 ? need * 2 : need;
        char *p = realloc(terminal_update.text, cap);
        if (!p) return -1;
        terminal_update.text = p;
        terminal_update.cap = cap;
    }
    if (len) memcpy(terminal_update.text + terminal_update.len, text, len);
    terminal_update.len = need;
    return 0;
}

void linenoiseBeginUpdate(int fd) {
    if (terminal_update.depth++) return;
    terminal_update.fd = fd;
    terminal_update.len = 0;
    linenoiseWrite(fd, "\x1b[?2026h", 8);
}

void linenoiseEndUpdate(void) {
    if (!terminal_update.depth || terminal_update.depth > 1) {
        if (terminal_update.depth) terminal_update.depth--;
        return;
    }
    linenoiseWrite(terminal_update.fd, "\x1b[?2026l", 8);
    terminal_update.depth = 0;
    terminalWrite(terminal_update.fd, terminal_update.text, terminal_update.len);
    terminal_update.len = 0;
}

#define LINENOISE_DEFAULT_HISTORY_MAX_LEN 100
#define LINENOISE_MAX_LINE (1024*1024)      // That will get dynamically allocated
#define LINENOISE_INITIAL_BUFLEN 4096
#define PASTE_FOLD_THRESHOLD 200            // Min bytes to fold a single-line paste.
#define HISTORY_FOLD_THRESHOLD 4096         // Min bytes to fold single-line history.
#define HISTORY_FOLD_MULTILINE_LINES 16     // Min lines to fold shorter history.
#define HISTORY_FOLD_CONTEXT 96             // Context chars kept around history folds.
#define PASTE_MAX_BYTES LINENOISE_MAX_LINE
static char *unsupported_term[] = {"dumb","cons25","emacs",NULL};
static linenoiseCompletionCallback *completionCallback = NULL;
static linenoiseHintsCallback *hintsCallback = NULL;
static linenoiseFreeHintsCallback *freeHintsCallback = NULL;
static char *linenoiseReadLine(FILE *fp, int *err);
static char *linenoiseNoTTY(void);
static void refreshLineWithFlags(struct linenoiseState *l, int flags);
static void linenoiseFoldClear(struct linenoiseState *l);

static struct termios orig_termios; /* In order to restore at exit.*/
static int maskmode = 0; /* Show "***" instead of input. For passwords. */
static int rawmode_input = STDIN_FILENO;
static int rawmode = 0; /* For atexit() function to check if restore is needed*/
static int rawmode_output = STDOUT_FILENO; /* fd used for terminal escapes. */
static int mlmode = 0;  /* Multi line mode. Default is single line. */
static int atexit_registered = 0; /* Register atexit just 1 time. */
static int history_max_len = LINENOISE_DEFAULT_HISTORY_MAX_LEN;
static int history_len = 0;
static char **history = NULL;
static size_t history_start;
static size_t historySlot(size_t i) {
    return (history_start + i) % (size_t)history_max_len;
}

/* =========================== UTF-8 support ================================ */

/* Zero needs more input. An invalid sequence consumes its first byte. */
size_t linenoiseUtf8Decode(const char *s, size_t len, uint32_t *cp) {
    if (!len) return 0;
    unsigned lead = (unsigned char)*s;
    if (lead < 128) { *cp = lead; return 1; }
    *cp = 0xfffd;
    if (lead < 0xc2 || lead > 0xf4) return 1;
    size_t n = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    uint32_t v = lead & (0x7f >> n);
    for (size_t i = 1; i < n; i++) {
        if (i == len) return 0;
        unsigned b = (unsigned char)s[i];
        if ((b & 0xc0) != 0x80) return 1;
        v = (v << 6) | (b & 63);
    }
    if (v > 0x10ffff || (v >= 0xd800 && v <= 0xdfff) ||
        (n == 3 && v < 0x800) || (n == 4 && v < 0x10000)) return 1;
    *cp = v;
    return n;
}

/* Check if codepoint is a variation selector (emoji style modifiers). */
static int isVariationSelector(uint32_t cp) {
    return cp == 0xFE0E || cp == 0xFE0F;  /* Text/emoji style */
}

/* Check if codepoint is a skin tone modifier. */
static int isSkinToneModifier(uint32_t cp) {
    return cp >= 0x1F3FB && cp <= 0x1F3FF;
}

/* Check if codepoint is Zero Width Joiner. */
static int isZWJ(uint32_t cp) {
    return cp == 0x200D;
}

/* Check if codepoint is a Regional Indicator (for flag emoji). */
static int isRegionalIndicator(uint32_t cp) {
    return cp >= 0x1F1E6 && cp <= 0x1F1FF;
}

/* Check if codepoint is a combining mark or other zero-width character. */
static int isCombiningMark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) ||   /* Combining Diacriticals */
           (cp >= 0x1AB0 && cp <= 0x1AFF) ||   /* Combining Diacriticals Extended */
           (cp >= 0x1DC0 && cp <= 0x1DFF) ||   /* Combining Diacriticals Supplement */
           (cp >= 0x20D0 && cp <= 0x20FF) ||   /* Combining Diacriticals for Symbols */
           (cp >= 0xFE20 && cp <= 0xFE2F);     /* Combining Half Marks */
}

/* Check if codepoint extends the previous character (doesn't start a new grapheme). */
static int isGraphemeExtend(uint32_t cp) {
    return isVariationSelector(cp) || isSkinToneModifier(cp) ||
           isZWJ(cp) || isCombiningMark(cp);
}

/* Decode the UTF-8 codepoint ending at position 'pos' (exclusive) and
 * return its value. Also sets *cplen to the byte length of the codepoint. */
static uint32_t utf8DecodePrev(const char *buf, size_t pos, size_t *cplen) {
    if (pos == 0) {
        *cplen = 0;
        return 0;
    }
    /* Scan backwards to find the start byte. */
    size_t i = pos;
    do {
        i--;
    } while (i > 0 && (pos - i) < 4 && ((unsigned char)buf[i] & 0xC0) == 0x80);
    uint32_t cp;
    *cplen = pos - i;
    if (linenoiseUtf8Decode(buf + i, *cplen, &cp) == *cplen) return cp;
    *cplen = 1;
    return 0xfffd;
}

/* Find an unambiguous boundary, then apply the same segmentation as Right.
 * Regional indicators must pair from the left edge of their run. */
static size_t utf8PrevCharLen(const char *buf, size_t pos) {
    if (!pos) return 0;
    size_t at = pos, n;
    uint32_t cp = utf8DecodePrev(buf, at, &n);
    at -= n;
    while (at) {
        uint32_t prev = utf8DecodePrev(buf, at, &n);
        if (!isGraphemeExtend(cp) && !isRegionalIndicator(cp) && !isZWJ(prev)) break;
        at -= n;
        cp = prev;
    }
    while (at < pos) {
        size_t step = linenoiseNextGrapheme(buf + at, pos - at, NULL);
        if (!step) step = 1;
        if (at + step == pos) return step;
        at += step;
    }
    return 1;
}

/* Given a buffer, position and total length, return the byte length of the
 * grapheme cluster at the current position. */
static size_t utf8NextCharLen(const char *buf, size_t pos, size_t len) {
    if (pos >= len) return 0;
    size_t n = linenoiseNextGrapheme(buf + pos, len - pos, NULL);
    return n ? n : 1;
}

/* Return the display width of a Unicode codepoint. This is a heuristic
 * that works for most common cases:
 * - Control chars and zero-width: 0 columns
 * - Grapheme-extending chars (VS, skin tone, ZWJ): 0 columns
 * - ASCII printable: 1 column
 * - Wide chars (CJK, emoji, fullwidth): 2 columns
 * - Everything else: 1 column
 *
 * This is not a full wcwidth() implementation, but a minimal heuristic
 * that handles emoji and CJK characters reasonably well. */
static int utf8CharWidth(uint32_t cp) {
    /* Control characters and combining marks: zero width. */
    if (cp < 32 || (cp >= 0x7F && cp < 0xA0)) return 0;
    if (isCombiningMark(cp)) return 0;

    /* Grapheme-extending characters: zero width.
     * These modify the preceding character rather than taking space. */
    if (isVariationSelector(cp)) return 0;
    if (isSkinToneModifier(cp)) return 0;
    if (isZWJ(cp)) return 0;

    /* Wide character ranges - these display as 2 columns:
     * - CJK Unified Ideographs and Extensions
     * - Fullwidth forms
     * - Various emoji ranges */
    if (cp >= 0x1100 &&
        (cp <= 0x115F ||                      /* Hangul Jamo */
         cp == 0x2329 || cp == 0x232A ||      /* Angle brackets */
         (cp >= 0x231A && cp <= 0x231B) ||    /* Watch, Hourglass */
         (cp >= 0x23E9 && cp <= 0x23F3) ||    /* Various symbols */
         (cp >= 0x23F8 && cp <= 0x23FA) ||    /* Various symbols */
         (cp >= 0x25AA && cp <= 0x25AB) ||    /* Small squares */
         (cp >= 0x25FB && cp <= 0x25FE) ||    /* Squares */
         (cp >= 0x2600 && cp <= 0x26FF) ||    /* Misc Symbols (sun, cloud, etc) */
         (cp >= 0x2700 && cp <= 0x27BF) ||    /* Dingbats (❤, ✂, etc) */
         (cp >= 0x2934 && cp <= 0x2935) ||    /* Arrows */
         (cp >= 0x2B05 && cp <= 0x2B07) ||    /* Arrows */
         (cp >= 0x2B1B && cp <= 0x2B1C) ||    /* Squares */
         cp == 0x2B50 || cp == 0x2B55 ||      /* Star, circle */
         (cp >= 0x2E80 && cp <= 0xA4CF &&
          cp != 0x303F) ||                    /* CJK ... Yi */
         (cp >= 0xAC00 && cp <= 0xD7A3) ||    /* Hangul Syllables */
         (cp >= 0xF900 && cp <= 0xFAFF) ||    /* CJK Compatibility Ideographs */
         (cp >= 0xFE10 && cp <= 0xFE1F) ||    /* Vertical forms */
         (cp >= 0xFE30 && cp <= 0xFE6F) ||    /* CJK Compatibility Forms */
         (cp >= 0xFF00 && cp <= 0xFF60) ||    /* Fullwidth Forms */
         (cp >= 0xFFE0 && cp <= 0xFFE6) ||    /* Fullwidth Signs */
         (cp >= 0x1F1E6 && cp <= 0x1F1FF) ||  /* Regional Indicators (flags) */
         (cp >= 0x1F300 && cp <= 0x1F64F) ||  /* Misc Symbols and Emoticons */
         (cp >= 0x1F680 && cp <= 0x1F6FF) ||  /* Transport and Map Symbols */
         (cp >= 0x1F900 && cp <= 0x1F9FF) ||  /* Supplemental Symbols */
         (cp >= 0x1FA00 && cp <= 0x1FAFF) ||  /* Chess, Extended-A */
         (cp >= 0x20000 && cp <= 0x2FFFF)))   /* CJK Extension B and beyond */
        return 2;

    return 1; /* Default: single width */
}

int linenoiseCharacterWidth(uint32_t cp) {
    return utf8CharWidth(cp);
}

size_t linenoiseNextGrapheme(const char *s, size_t len, int *width) {
    uint32_t cp;
    size_t used = linenoiseUtf8Decode(s, len, &cp);
    if (!used) { if (width) *width = 0; return 0; }
    int w = utf8CharWidth(cp), regional = isRegionalIndicator(cp), joined = 0;
    while (used < len) {
        size_t n = linenoiseUtf8Decode(s + used, len - used, &cp);
        if (!n) break;
        if (joined) {
            if (utf8CharWidth(cp) > w) w = utf8CharWidth(cp);
            joined = 0;
        } else if (isZWJ(cp)) {
            joined = 1;
        } else if (isGraphemeExtend(cp)) {
            if (cp == 0xfe0f && w) w = 2;
        } else if (regional && isRegionalIndicator(cp)) {
            regional = 0;
        } else break;
        used += n;
    }
    if (width) *width = w;
    return used;
}

/* If s[] points at an ANSI CSI escape sequence (e.g. a color change like
 * ESC [ 1 ; 32 m), return its length in bytes. Otherwise return 0.
 *
 * The caller must have already verified that s[0] == ESC (0x1b). The
 * sequence layout follows ECMA-48: ESC '[' , parameter bytes (0x30-0x3f),
 * intermediate bytes (0x20-0x2f), and a final byte (0x40-0x7e). */
static size_t ansiEscapeLen(const char *s, size_t len) {
    size_t i;
    if (len < 2 || s[1] != '[') return 0;
    i = 2;
    while (i < len && (unsigned char)s[i] >= 0x30 && (unsigned char)s[i] <= 0x3f) i++;
    while (i < len && (unsigned char)s[i] >= 0x20 && (unsigned char)s[i] <= 0x2f) i++;
    if (i >= len || (unsigned char)s[i] < 0x40 || (unsigned char)s[i] > 0x7e) return 0;
    return i + 1;
}

/* Calculate the display width of a UTF-8 string of 'len' bytes.
 * This is used for cursor positioning in the terminal.
 * Handles grapheme clusters: characters joined by ZWJ contribute 0 width
 * after the first character in the sequence.
 * ANSI CSI escape sequences (e.g. color codes in the prompt) are treated
 * as zero-width. */
static size_t utf8StrWidth(const char *s, size_t len) {
    size_t width = 0;
    for (size_t i = 0; i < len;) {
        if (s[i] == 0x1b) {
            size_t skip = ansiEscapeLen(s + i, len - i);
            if (skip) { i += skip; continue; }
        }
        int w = 0;
        size_t n = linenoiseNextGrapheme(s + i, len - i, &w);
        if (!n) break;
        width += (size_t)w;
        i += n;
    }
    return width;
}

/* Return the display width of a single UTF-8 character at position 's'. */
static int utf8SingleCharWidth(const char *s, size_t len) {
    int width = 0;
    linenoiseNextGrapheme(s, len, &width);
    return width;
}

enum KEY_ACTION{
	KEY_NULL = 0,	    /* NULL */
	CTRL_A = 1,         /* Ctrl+a */
	CTRL_B = 2,         /* Ctrl-b */
	CTRL_C = 3,         /* Ctrl-c */
	CTRL_D = 4,         /* Ctrl-d */
	CTRL_E = 5,         /* Ctrl-e */
	CTRL_F = 6,         /* Ctrl-f */
	CTRL_H = 8,         /* Ctrl-h */
	TAB = 9,            /* Tab */
	CTRL_K = 11,        /* Ctrl+k */
	CTRL_L = 12,        /* Ctrl+l */
	ENTER = 13,         /* Enter */
	CTRL_N = 14,        /* Ctrl-n */
	CTRL_P = 16,        /* Ctrl-p */
	CTRL_T = 20,        /* Ctrl-t */
	CTRL_U = 21,        /* Ctrl+u */
	CTRL_W = 23,        /* Ctrl+w */
	ESC = 27,           /* Escape */
	BACKSPACE =  127    /* Backspace */
};

static void linenoiseAtExit(void);
int linenoiseHistoryAdd(const char *line);
#define REFRESH_CLEAN (1<<0)    // Clean the old prompt from the screen
#define REFRESH_WRITE (1<<1)    // Rewrite the prompt on the screen.
#define REFRESH_ALL (REFRESH_CLEAN|REFRESH_WRITE) // Do both.
static void refreshLine(struct linenoiseState *l);
/* ======================= Low level terminal handling ====================== */

/* Enable "mask mode". When it is enabled, instead of the input that
 * the user is typing, the terminal will just display a corresponding
 * number of asterisks, like "****". This is useful for passwords and other
 * secrets that should not be displayed. */
void linenoiseMaskModeEnable(void) {
    maskmode = 1;
}

/* Disable mask mode. */
void linenoiseMaskModeDisable(void) {
    maskmode = 0;
}

/* Set if to use or not the multi line mode. */
void linenoiseSetMultiLine(int ml) {
    mlmode = ml;
}

/* Return true if the terminal name is in the list of terminals we know are
 * not able to understand basic escape sequences. */
static int isUnsupportedTerm(void) {
    char *term = getenv("TERM");
    int j;

    if (term == NULL) return 0;
    for (j = 0; unsupported_term[j]; j++)
        if (!strcasecmp(term,unsupported_term[j])) return 1;
    return 0;
}

static void linenoiseMakeRawMode(struct termios *raw) {
    raw->c_iflag &= ~(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw->c_oflag &= ~(OPOST);
    raw->c_cflag |= (CS8);
    raw->c_lflag &= ~(ECHO | ICANON | IEXTEN | ISIG);
    raw->c_cc[VMIN] = 1;
    raw->c_cc[VTIME] = 0;
}

static int linenoiseTermiosRawFieldsEqual(const struct termios *a,
                                          const struct termios *b) {
    return a->c_iflag == b->c_iflag &&
           a->c_oflag == b->c_oflag &&
           a->c_cflag == b->c_cflag &&
           a->c_lflag == b->c_lflag &&
           a->c_cc[VMIN] == b->c_cc[VMIN] &&
           a->c_cc[VTIME] == b->c_cc[VTIME];
}

/* Never consume input just because the editor changes modes. */
static int enableRawMode(int fd) {
    if (!atexit_registered) {
        atexit(linenoiseAtExit);
        atexit_registered = 1;
    }
    rawmode_input = fd;
    if (getenv("LINENOISE_ASSUME_TTY")) {
        rawmode = 1;
        return 0;
    }
    if (tcgetattr(fd,&orig_termios) == -1) return -1;
    struct termios raw = orig_termios;
    linenoiseMakeRawMode(&raw);
    if (tcsetattr(fd,TCSANOW,&raw) < 0) return -1;
    rawmode = 1;
    /* Ask the terminal to wrap paste input between ESC[200~ and ESC[201~. */
    if (write(rawmode_output, "\x1b[?2004h", 8) == -1) {}
    return 0;
}

static void disableRawMode(int fd) {
    /* Test mode: nothing to restore. */
    if (getenv("LINENOISE_ASSUME_TTY")) {
        rawmode = 0;
        return;
    }
    /* Don't even check the return value as it's too late. */
    if (rawmode && tcsetattr(fd,TCSANOW,&orig_termios) != -1) {
        /* Leave bracketed paste mode when leaving raw mode. */
        if (write(rawmode_output, "\x1b[?2004l", 8) == -1) {}
        rawmode = 0;
    }
}

/* Re-enable raw mode if a child process changed the terminal state.  This is
 * useful when the application spawns external processes that may reset the
 * terminal to cooked mode.  This is deliberately conservative: while an editor
 * is active, orig_termios must remain the cooked-mode state used by
 * disableRawMode(), so never replace it with the current terminal attributes.
 * TCSANOW avoids discarding bytes the user typed while the child was running. */
void linenoiseRestoreRawMode(void) {
    if (getenv("LINENOISE_ASSUME_TTY")) return;
    if (!rawmode) return;
    if (!isatty(rawmode_input)) return;
    struct termios current, raw = orig_termios;
    linenoiseMakeRawMode(&raw);
    if (tcgetattr(rawmode_input, &current) == -1) return;
    if (!linenoiseTermiosRawFieldsEqual(&current, &raw))
        tcsetattr(rawmode_input, TCSANOW, &raw);
    /* Re-enable bracketed paste mode in case the child disabled it. */
    if (write(rawmode_output, "\x1b[?2004h", 8) == -1) {}
}

/* Cursor-position reports share the keyboard stream. Never block the event
 * loop waiting for a report on terminals with no window-size ioctl. */
static int getColumns(int ifd, int ofd) {
    const char *env = getenv("LINENOISE_COLS");
    if (env) {
        long n = strtol(env, NULL, 10);
        if (n > 0 && n <= UINT16_MAX) return (int)n;
    }
    struct winsize ws;
    if ((ioctl(ofd,TIOCGWINSZ,&ws) == 0 && ws.ws_col) ||
        (ioctl(ifd,TIOCGWINSZ,&ws) == 0 && ws.ws_col)) return ws.ws_col;
    return 80;
}

/* Clear the screen. Used to handle ctrl+l */
void linenoiseClearScreen(void) {
    if (write(STDOUT_FILENO,"\x1b[H\x1b[2J",7) <= 0) {
        /* nothing to do, just to avoid warning. */
    }
}

/* Beep, used for completion when there is nothing to complete or when all
 * the choices were already shown. */
static void linenoiseBeep(void) {
    fprintf(stderr, "\x7");
    fflush(stderr);
}

/* ============================== Completion ================================ */

/* Keep the exact choices shown until the user decides. A redraw or an
 * intervening file change must not substitute a different command. */
static void endCompletion(struct linenoiseState *l) {
    linenoiseCompletions c=l->choices;
    for (size_t i=0;i<c.len;i++) free(c.cvec[i]);
    free(c.cvec);
    l->choices=(linenoiseCompletions){0};
    l->in_completion=0;
}

static void refreshLineWithCompletion(struct linenoiseState *l, int flags) {
    if (l->completion_idx>=l->choices.len) {
        refreshLineWithFlags(l,flags);
        return;
    }
    char *buf=l->buf;
    size_t len=l->len, pos=l->pos;
    int folds=l->fold_count;
    l->buf=l->choices.cvec[l->completion_idx];
    l->pos=l->len=strlen(l->buf);
    l->fold_count=0;
    refreshLineWithFlags(l,flags);
    l->buf=buf; l->len=len; l->pos=pos; l->fold_count=folds;
}

static int linenoiseEditGrow(struct linenoiseState *l, size_t needed);

static int completeLine(struct linenoiseState *l, int key) {
    linenoiseCompletions *c=&l->choices;
    if (key==TAB) {
        if (!l->in_completion) {
            completionCallback(l->buf,c);
            if (!c->len) { endCompletion(l); linenoiseBeep(); return 0; }
            l->in_completion=1;
            l->completion_idx=0;
        } else {
            l->completion_idx=(l->completion_idx+1)%(c->len+1);
            if (l->completion_idx==c->len) linenoiseBeep();
        }
        refreshLineWithCompletion(l,REFRESH_ALL);
        return 0;
    }
    if (key!=ESC && l->completion_idx<c->len) {
        const char *s=c->cvec[l->completion_idx];
        size_t n=strlen(s);
        if (linenoiseEditGrow(l,n)==0) {
            memcpy(l->buf,s,n+1);
            l->len=l->pos=n;
            linenoiseFoldClear(l);
        } else { linenoiseBeep(); key=0; }
    }
    endCompletion(l);
    refreshLine(l);
    return key;
}

/* Register a callback function to be called for tab-completion. */
void linenoiseSetCompletionCallback(linenoiseCompletionCallback *fn) {
    completionCallback = fn;
}

/* Register a hits function to be called to show hits to the user at the
 * right of the prompt. */
void linenoiseSetHintsCallback(linenoiseHintsCallback *fn) {
    hintsCallback = fn;
}

/* Register a function to free the hints returned by the hints callback
 * registered with linenoiseSetHintsCallback(). */
void linenoiseSetFreeHintsCallback(linenoiseFreeHintsCallback *fn) {
    freeHintsCallback = fn;
}

/* This function is used by the callback function registered by the user
 * in order to add completion options given the input string when the
 * user typed <tab>. See the example.c source code for a very easy to
 * understand example. */
void linenoiseAddCompletion(linenoiseCompletions *lc, const char *str) {
    if (!(lc->len & (lc->len-1))) {
        if (lc->len > SIZE_MAX/sizeof(char *)/2) return;
        size_t cap = lc->len ? 2*lc->len : 1;
        char **next = realloc(lc->cvec,cap*sizeof(*next));
        if (!next) return;
        lc->cvec = next;
    }
    char *copy = strdup(str);
    if (copy) lc->cvec[lc->len++] = copy;
}

/* =========================== Line editing ================================= */

static int linenoiseStatusActive(struct linenoiseState *l) {
    return l->status && l->status[0];
}

static int linenoiseStatusRows(struct linenoiseState *l) {
    if (!linenoiseStatusActive(l)) return 0;
    int rows = 1;
    for (char *p = l->status; *p; p++)
        rows += *p == '\n' && p[1];
    return rows;
}

/* Append at most maxcols terminal cells of UTF-8 text.  Status text is
 * expected to be plain text, with styling supplied separately by the caller,
 * but we still treat ANSI CSI escapes as zero-width so a caller can pass a
 * pre-colored status without corrupting cursor accounting. */
static size_t writeClipped(int fd, const char *s, size_t len,
                                  size_t maxcols) {
    size_t i = 0, width = 0;
    while (i < len) {
        if (s[i] == 0x1b) {
            size_t skip = ansiEscapeLen(s + i, len - i);
            if (skip > 0) {
                i += skip;
                continue;
            }
        }

        int cwidth;
        size_t clen = linenoiseNextGrapheme(s + i, len - i, &cwidth);
        if (!clen) break;
        if (width + (size_t)cwidth > maxcols) break;
        width += cwidth;
        i += clen;
    }
    linenoiseWrite(fd, s, i);
    return width;
}

static void refreshStatusLinePart(struct linenoiseState *l,
                                  const char *s, size_t len, int row) {
    size_t width = 0;
    size_t cols = l->cols ? l->cols : 80;
    if (row > 0) {
        char seq[64];
        int n = snprintf(seq, sizeof(seq), "\x1b[%d;1H", row);
        linenoiseWrite(l->ofd, seq, n);
    } else linenoiseWrite(l->ofd, "\r\n", 2);
    /* Fill the complete status row explicitly.  Some terminals do not paint
     * cells cleared by EL with the current SGR background, so relying on
     * ESC[0K makes an inverse-video status line stop at the text.  Disable
     * autowrap only while writing the footer so painting the last column does
     * not move the cursor to the next row. */
    linenoiseWrite(l->ofd, "\x1b[?7l", 5);
    if (l->status_start) linenoiseWrite(l->ofd, l->status_start, (int)strlen(l->status_start));
    width = writeClipped(l->ofd, s, len, cols);
    static const char pad[] = "                                                                ";
    while (width < cols) {
        size_t n = cols - width < sizeof(pad) ? cols - width : sizeof(pad) - 1;
        linenoiseWrite(l->ofd, pad, n);
        width += n;
    }
    if (l->status_end) linenoiseWrite(l->ofd, l->status_end, (int)strlen(l->status_end));
    linenoiseWrite(l->ofd, "\x1b[?7h", 5);
}

static void refreshStatusLine(struct linenoiseState *l, int row) {
    const char *p = l->status;
    while (p && *p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        refreshStatusLinePart(l, p, len, row);
        if (row > 0) row++;
        if (!nl) break;
        p = nl + 1;
    }
}

int linenoiseRefreshStatus(struct linenoiseState *l) {
    if (!l->oldrows || l->screen_cursor_row <= 0 || l->screen_cursor_col <= 0 ||
        l->oldstatusrows != (size_t)linenoiseStatusRows(l)) return 0;
    char seq[64];
    linenoiseBeginUpdate(l->ofd);
    int last_input_row = l->screen_cursor_row - l->oldrpos + (int)l->oldrows;
    int n = snprintf(seq, sizeof(seq), "\x1b[0m\x1b[%d;1H", last_input_row);
    linenoiseWrite(l->ofd, seq, n);
    refreshStatusLine(l, last_input_row + 1);
    n = snprintf(seq, sizeof(seq), "\x1b[0m\x1b[%d;%dH", l->screen_cursor_row, l->screen_cursor_col);
    linenoiseWrite(l->ofd, seq, n);

    linenoiseEndUpdate();
    return 1;
}

/* A fold is a display-only replacement for a range in l->buf. The edited
 * buffer always keeps the real bytes; refresh code asks linenoiseRenderBuffer()
 * for a temporary printable version plus the cursor position inside it. */
struct linenoiseFold {
    size_t start;
    size_t end;
    char display[64];
    size_t displaylen;
};

struct linenoiseFolds {
    int count;
    struct linenoiseFold fold[LINENOISE_MAX_FOLDS];
};

/* Return the number of logical lines in the range. */
static size_t foldCountLines(const char *buf, size_t len) {
    size_t lines = 1, j;
    for (j = 0; j < len; j++) {
        if (buf[j] == '\n') lines++;
    }
    return lines;
}

/* Return true if the text should be folded: if it contains newlines or is at
 * least PASTE_FOLD_THRESHOLD bytes long. */
static int shouldFoldText(const char *buf, size_t len) {
    return memchr(buf, '\n', len) != NULL || len >= PASTE_FOLD_THRESHOLD;
}

/* History recall should not aggressively hide normal prompts.  A single-line
 * entry is folded only when it is very large; multiline history is folded if
 * it is large or spans many terminal rows. */
static int shouldFoldHistoryText(const char *buf, size_t len) {
    return len >= HISTORY_FOLD_THRESHOLD ||
           foldCountLines(buf, len) >= HISTORY_FOLD_MULTILINE_LINES;
}

/* Fill f->display with the text shown instead of the folded range. */
static void foldSetRenderedText(struct linenoiseFold *f, size_t lines) {
    size_t hidden = f->end - f->start;
    int n;

    if (lines > 1)
        n = snprintf(f->display,sizeof(f->display),"[... %zu pasted lines ...]",lines);
    else
        n = snprintf(f->display,sizeof(f->display),"[... %zu pasted chars ...]",hidden);
    if (n < 0) n = 0;
    f->displaylen = (size_t)n;
}

/* Populate f with one fold reconstructed from a history entry. History stores
 * the real text, but not the original paste boundaries, so we reconstruct
 * an approximation of text we want to hide on the fly: if it is long or
 * contains newlines. */
static int linenoiseBuildHistoryFold(struct linenoiseState *l, struct linenoiseFold *f) {
    f->start = f->end = f->displaylen = 0;
    if (l->len == 0 || maskmode) return 0;
    if (!shouldFoldHistoryText(l->buf,l->len)) return 0;

    f->start = 0;
    f->end = l->len;
    if (l->len > HISTORY_FOLD_CONTEXT*2) {
        size_t pos = 0, chars = 0;
        int nl = 0;

        /* We leave (if possible) a few chars on
         * the start before the fold, to give context. */
        while (pos < l->len && chars < HISTORY_FOLD_CONTEXT) {
            size_t step = utf8NextCharLen(l->buf,pos,l->len);
            if (step == 0 || pos + step > l->len) break;
            if (l->buf[pos] == '\n') nl = 1;
            pos += step;
            chars++;
        }
        f->start = nl ? 0 : pos;

        /* And also on the end side. */
        pos = l->len;
        chars = 0;
        nl = 0;
        while (pos > 0 && chars < HISTORY_FOLD_CONTEXT) {
            size_t step = utf8PrevCharLen(l->buf,pos);
            if (step == 0 || step > pos) break;
            pos -= step;
            if (l->buf[pos] == '\n') nl = 1;
            chars++;
        }
        f->end = nl ? l->len : pos;
        if (f->start >= f->end) {
            f->start = 0;
            f->end = l->len;
        }
    }
    return 1;
}

/* Populate fs with the folds to render for the current buffer. As a side
 * effect, the rendered text of each fold is updated. Return 1 if folding
 * should be used, or 0 if the buffer should be rendered as-is. */
static int linenoiseGetRenderFolds(struct linenoiseState *l, struct linenoiseFolds *fs) {
    int j;

    fs->count = 0;
    if (l->len == 0 || maskmode) return 0;

    for (j = 0; j < l->fold_count; j++) {
        struct linenoiseFold *f;
        size_t start = l->fold_start[j];
        size_t end = l->fold_end[j];

        if (start >= end || end > l->len) continue;
        f = fs->fold + fs->count++;
        f->start = start;
        f->end = end;
        foldSetRenderedText(f,l->fold_lines[j]);
    }
    return fs->count != 0;
}

/* Borrow ordinary text. Only a folded view needs separate storage. */
static int linenoiseRenderBuffer(struct linenoiseState *l, char **out, size_t *outlen, size_t *outpos) {
    struct linenoiseFolds fs;
    size_t len, pos, src, dst;
    char *r;
    int j, pos_set = 0;

    if (!linenoiseGetRenderFolds(l,&fs)) {
        *out = l->buf;
        *outlen = l->len;
        *outpos = l->pos;
        return 0;
    }

    /* Gaps are copied as-is, folded ranges are replaced by their markers.
     * The bytes inside each [start,end) range stay in l->buf but are not
     * emitted to the terminal. */
    len = l->len;
    for (j = 0; j < fs.count; j++) {
        struct linenoiseFold *f = fs.fold+j;
        len -= f->end - f->start;
        len += f->displaylen;
    }
    if (len>=l->render_cap) {
        size_t cap=(len+1)*2;
        r=realloc(l->render,cap);
        if (!r) return -1;
        l->render=r;
        l->render_cap=cap;
    }
    r=l->render;

    src = dst = 0;
    pos = 0;
    for (j = 0; j < fs.count; j++) {
        struct linenoiseFold *f = fs.fold+j;
        size_t gap = f->start - src;

        if (!pos_set && l->pos <= f->start) {
            pos = dst + (l->pos - src);
            pos_set = 1;
        }
        memcpy(r+dst,l->buf+src,gap);
        dst += gap;

        if (!pos_set && l->pos < f->end) {
            pos = dst + f->displaylen;
            pos_set = 1;
        }
        memcpy(r+dst,f->display,f->displaylen);
        dst += f->displaylen;
        if (!pos_set && l->pos == f->end) {
            pos = dst;
            pos_set = 1;
        }
        src = f->end;
    }
    if (!pos_set) pos = dst + (l->pos - src);
    memcpy(r+dst,l->buf+src,l->len-src);
    r[len] = '\0';

    *out = r;
    *outlen = len;
    *outpos = pos;
    return 0;
}

/* Return the number of bytes to move right from pos. If pos is at the start of
 * a folded range, the whole hidden range is skipped by one cursor movement. */
static size_t linenoiseEditNextLen(struct linenoiseState *l, size_t pos) {
    if (!maskmode) for (int j=0; j<l->fold_count; j++)
        if (pos == l->fold_start[j]) return l->fold_end[j] - l->fold_start[j];
    return utf8NextCharLen(l->buf,pos,l->len);
}

/* Return the number of bytes to move left from pos. If pos is at the end of a
 * folded range, the whole hidden range is skipped by one cursor movement. */
static size_t linenoiseEditPrevLen(struct linenoiseState *l, size_t pos) {
    if (!maskmode) for (int j=0; j<l->fold_count; j++)
        if (pos == l->fold_end[j]) return l->fold_end[j] - l->fold_start[j];
    return utf8PrevCharLen(l->buf,pos);
}

/* Add a fold range, keeping the array sorted by start offset. */
static void linenoiseFoldAdd(struct linenoiseState *l, size_t start, size_t end) {
    int j;

    if (start >= end || l->fold_count == LINENOISE_MAX_FOLDS) return;
    j = l->fold_count;
    while (j > 0 && start < l->fold_start[j-1]) {
        l->fold_start[j] = l->fold_start[j-1];
        l->fold_end[j] = l->fold_end[j-1];
        l->fold_lines[j] = l->fold_lines[j-1];
        j--;
    }
    l->fold_start[j] = start;
    l->fold_end[j] = end;
    l->fold_lines[j] = foldCountLines(l->buf + start, end - start);
    l->fold_count++;
}

/* Clear all remembered fold ranges. */
static void linenoiseFoldClear(struct linenoiseState *l) {
    l->fold_count = 0;
}

/* Remove one remembered fold range. */
static void linenoiseFoldRemove(struct linenoiseState *l, int j) {
    memmove(l->fold_start+j,l->fold_start+j+1,
            sizeof(size_t)*(l->fold_count-j-1));
    memmove(l->fold_end+j,l->fold_end+j+1,
            sizeof(size_t)*(l->fold_count-j-1));
    memmove(l->fold_lines+j,l->fold_lines+j+1,
            sizeof(size_t)*(l->fold_count-j-1));
    l->fold_count--;
}

/* Return true if [pos,pos+len) overlaps any folded range. */
static int linenoiseRangeOverlapsFold(struct linenoiseState *l, size_t pos, size_t len) {
    size_t end = pos + len;
    int j;

    for (j = 0; j < l->fold_count; j++) {
        if (end > l->fold_start[j] && pos < l->fold_end[j])
            return 1;
    }
    return 0;
}

/* Adjust fold ranges after an insertion. If insertion somehow lands inside a
 * fold, remove that fold because it no longer maps to an unchanged range. */
static void linenoiseAdjustFoldsAfterInsert(struct linenoiseState *l, size_t pos, size_t len) {
    int j = 0;

    while (j < l->fold_count) {
        if (pos <= l->fold_start[j]) {
            l->fold_start[j] += len;
            l->fold_end[j] += len;
            j++;
        } else if (pos < l->fold_end[j]) {
            linenoiseFoldRemove(l,j);
        } else {
            j++;
        }
    }
}

/* Adjust fold ranges after a deletion. If deletion overlaps a fold, remove
 * that fold because it no longer maps to an unchanged range. */
static void linenoiseAdjustFoldsAfterDelete(struct linenoiseState *l, size_t pos, size_t len) {
    size_t end = pos + len;
    int j = 0;

    while (j < l->fold_count) {
        if (end <= l->fold_start[j]) {
            l->fold_start[j] -= len;
            l->fold_end[j] -= len;
            j++;
        } else if (pos >= l->fold_end[j]) {
            j++;
        } else {
            linenoiseFoldRemove(l,j);
        }
    }
}

/* Helper of refreshSingleLine() and refreshMultiLine() to show hints
 * to the right of the prompt. Now uses display widths for proper UTF-8. */
static void refreshShowHints(struct linenoiseState *l, int pwidth, size_t bufwidth) {
    if (hintsCallback) {
        char seq[64];
        int color = -1, bold = 0;
        char *hint;

        if (pwidth + bufwidth >= l->cols) return;
        hint = hintsCallback(l->buf,&color,&bold);
        if (hint) {
            if (bold == 1 && color == -1) color = 37;
            if (color != -1 || bold != 0)
                snprintf(seq,64,"\033[%d;%d;49m",bold,color);
            else
                seq[0] = '\0';
            linenoiseWrite(l->ofd, seq,strlen(seq));
            writeClipped(l->ofd, hint, strlen(hint), l->cols - pwidth - bufwidth);
            if (color != -1 || bold != 0)
                linenoiseWrite(l->ofd, "\033[0m",4);
            /* Call the function to free the hint returned. */
            if (freeHintsCallback) freeHintsCallback(hint);
        }
    }
}

/* Single line low level line refresh.
 *
 * Rewrite the currently edited line accordingly to the buffer content,
 * cursor position, and number of columns of the terminal.
 *
 * Flags is REFRESH_* macros. The function can just remove the old
 * prompt, just write it, or both.
 *
 * This function is UTF-8 aware and uses display widths (not byte counts)
 * for cursor positioning and horizontal scrolling. */
static void refreshSingleLine(struct linenoiseState *l, int flags) {
    char seq[64];
    size_t pwidth = utf8StrWidth(l->prompt, l->plen); /* Prompt display width */
    char *render = NULL;
    char *buf;
    size_t len;             /* Byte length of buffer to display */
    size_t pos;             /* Byte position of cursor in display buffer */
    size_t poscol;          /* Display column of cursor */
    size_t lencol;          /* Display width of buffer */
    size_t fullwidth;        /* Display width before horizontal trimming. */

    if (linenoiseRenderBuffer(l,&render,&len,&pos) == -1) return;
    buf = render;

    /* Calculate the display width up to cursor and total display width. */
    poscol = utf8StrWidth(buf, pos);
    lencol = pos == len ? poscol : utf8StrWidth(buf, len);
    fullwidth = lencol;

    /* Scroll the buffer horizontally if cursor is past the right edge.
     * We need to trim full UTF-8 characters from the left until the
     * cursor position fits within the terminal width. */
    while (pos && pwidth + poscol >= l->cols) {
        size_t clen = utf8NextCharLen(buf, 0, pos);
        int cwidth = utf8SingleCharWidth(buf, clen);
        buf += clen;
        len -= clen;
        pos -= clen;
        poscol -= cwidth;
        lencol -= cwidth;
    }

    /* Trim from the right if the line still doesn't fit. */
    while (len && pwidth + lencol > l->cols) {
        size_t clen = utf8PrevCharLen(buf, len);
        int cwidth = utf8SingleCharWidth(buf + len - clen, clen);
        len -= clen;
        lencol -= cwidth;
    }

    /* Cursor to left edge */
    linenoiseWrite(l->ofd, "\r", 1);

    if (flags & REFRESH_WRITE) {
        /* Write the prompt and the current buffer content */
        linenoiseWrite(l->ofd, l->prompt,l->plen);
        if (maskmode == 1) {
            /* In mask mode, we output one '*' per UTF-8 character, not byte */
            size_t i = 0;
            while (i < len) {
                linenoiseWrite(l->ofd, "*",1);
                i += utf8NextCharLen(buf, i, len);
            }
        } else {
            linenoiseWrite(l->ofd, buf,len);
        }
        /* Show hints if any. */
        refreshShowHints(l,pwidth,fullwidth);
    }

    /* Erase to right */
    linenoiseWrite(l->ofd, "\x1b[0K", 4);

    if (flags & REFRESH_WRITE) {
        /* Move cursor to original position (using display column, not byte). */
        if (poscol+pwidth) snprintf(seq,sizeof(seq),"\r\x1b[%zuC", poscol+pwidth);
        else strcpy(seq,"\r");
        linenoiseWrite(l->ofd, seq,strlen(seq));
    }

}

/* Multi line low level line refresh.
 *
 * Rewrite the currently edited line accordingly to the buffer content,
 * cursor position, and number of columns of the terminal.
 *
 * Flags is REFRESH_* macros. The function can just remove the old
 * prompt, just write it, or both.
 *
 * This function is UTF-8 aware and uses display widths for positioning. */
static void refreshMultiLine(struct linenoiseState *l, int flags) {
    char seq[64];
    size_t pwidth = utf8StrWidth(l->prompt, l->plen);  /* Prompt display width */
    char *render = NULL;
    size_t render_len, render_pos;
    size_t bufwidth;
    size_t poswidth;
    int rows; /* rows used by current rendered buffer. */
    int rpos = l->oldrpos;   /* cursor relative row from previous refresh. */
    int rpos2; /* rpos after refresh. */
    int layout_prompt_row = 0; /* Absolute row supplied by layout callback. */
    int col; /* column position, zero-based. */
    int old_rows = l->oldrows;
    int old_status_rows = l->oldstatusrows;
    int old_total_rows = old_rows + old_status_rows;
    int j;

    if (linenoiseRenderBuffer(l,&render,&render_len,&render_pos) == -1) return;
    bufwidth = utf8StrWidth(render, render_len);
    poswidth = render_pos == render_len ? bufwidth : utf8StrWidth(render, render_pos);
    rows = (pwidth+bufwidth+l->cols-1)/l->cols;
    if (!rows) rows = 1;
    int cursor_wrap_row = (pwidth || l->pos) &&
        render_pos == render_len &&
        (poswidth+pwidth) % l->cols == 0;
    if (cursor_wrap_row) rows++;

    /* First step: clear all the lines used before. To do so start by
     * going to the last row. */

    if (flags & REFRESH_CLEAN) {
        if (old_total_rows-rpos > 0) {
            snprintf(seq,64,"\x1b[%dB", old_total_rows-rpos);
            linenoiseWrite(l->ofd, seq,strlen(seq));
        }

        /* Now for every row clear it, go up. */
        for (j = 0; j < old_total_rows-1; j++) {
            snprintf(seq,64,"\r\x1b[0K\x1b[1A");
            linenoiseWrite(l->ofd, seq,strlen(seq));
        }

        /* Clear the top row too.  The status/footer path uses multiline
         * refresh even for a single prompt row; without this final clear,
         * linenoiseHide() leaves the accepted prompt+input visible and the
         * caller's next prompt appears duplicated below it. */
        if (old_total_rows > 0) {
            snprintf(seq,64,"\r\x1b[0K");
            linenoiseWrite(l->ofd, seq,strlen(seq));
        }
    }

    /* Some multiplexed users, such as ds4-agent, keep linenoise in a reserved
     * terminal area below an output scroll region.  The reserved area depends
     * on how many rows the edited input currently occupies.  Flush the cleanup
     * phase first, then let the owner resize/reposition the prompt area before
     * this refresh writes the new prompt. */
    if ((flags & REFRESH_WRITE) && l->layout_callback) {
        layout_prompt_row =
            l->layout_callback(l, (size_t)rows,
                               (size_t)linenoiseStatusRows(l),
                               l->layout_privdata);
    }

    if (flags & REFRESH_ALL) {
        /* Clean the top line. */
        snprintf(seq,64,"\r\x1b[0K");
        linenoiseWrite(l->ofd, seq,strlen(seq));
    }

    if (flags & REFRESH_WRITE) {
        /* Write the prompt and the current buffer content */
        linenoiseWrite(l->ofd, l->prompt,l->plen);
        if (maskmode == 1) {
            /* In mask mode, output one '*' per UTF-8 character, not byte */
            size_t i = 0;
            while (i < render_len) {
                linenoiseWrite(l->ofd, "*",1);
                i += utf8NextCharLen(render, i, render_len);
            }
        } else {
            linenoiseWrite(l->ofd, render,render_len);
        }

        /* Show hints if any. */
        refreshShowHints(l,pwidth,bufwidth);

        /* If we are at the very end of the screen with our prompt, we need to
         * emit a newline and move the prompt to the first column. */
        if (cursor_wrap_row) {
            linenoiseWrite(l->ofd, "\n",1);
            snprintf(seq,64,"\r");
            linenoiseWrite(l->ofd, seq,strlen(seq));
        }

        /* Move cursor to right position. */
        rpos2 = (pwidth+poswidth+l->cols)/l->cols; /* Current cursor relative row */

        if (linenoiseStatusActive(l)) {
            refreshStatusLine(l, layout_prompt_row > 0 ? layout_prompt_row + rows : 0);
        }

        /* Set column. */
        col = (pwidth+poswidth) % l->cols;
        if (layout_prompt_row > 0) {
            /* The owner has explicitly anchored the prompt block.  Avoid the
             * relative "go up from status row" cursor motion here: after the
             * scroll-region can grow or shrink, relative movement may be based
             * on stale physical rows and leave the prompt floating above the
             * terminal bottom. */
            l->screen_cursor_row = layout_prompt_row + rpos2 - 1;
            l->screen_cursor_col = 1 + col;
            snprintf(seq,64,"\x1b[%d;%dH", layout_prompt_row + rpos2 - 1,
                     1 + col);
        } else {
            l->screen_cursor_row = 0;
            l->screen_cursor_col = 0;
            /* Go up till we reach the expected position. */
            int rows_below_cursor = rows - rpos2 + linenoiseStatusRows(l);
            if (rows_below_cursor > 0) {
                snprintf(seq,64,"\x1b[%dA", rows_below_cursor);
                linenoiseWrite(l->ofd, seq,strlen(seq));
            }

            if (col)
                snprintf(seq,64,"\r\x1b[%dC", col);
            else
                snprintf(seq,64,"\r");
        }
        linenoiseWrite(l->ofd, seq,strlen(seq));
    }

    l->oldpos = l->pos;
    if (flags & REFRESH_WRITE) {
        l->oldrows = rows;
        l->oldstatusrows = (size_t)linenoiseStatusRows(l);
        l->oldrpos = rpos2;
    } else if (flags & REFRESH_CLEAN) {
        l->oldrows = 0;
        l->oldstatusrows = 0;
        l->oldrpos = 1;
        l->screen_cursor_row = 0;
        l->screen_cursor_col = 0;
    }

}

/* Calls the two low level functions refreshSingleLine() or
 * refreshMultiLine() according to the selected mode. */
static void refreshLineWithFlags(struct linenoiseState *l, int flags) {
    struct winsize ws;
    if (ioctl(l->ofd, TIOCGWINSZ, &ws) == 0 && ws.ws_col) l->cols = ws.ws_col;
    else if (!l->cols) l->cols = 80;
    linenoiseBeginUpdate(l->ofd);
    if (mlmode || linenoiseStatusActive(l) || l->oldstatusrows ||
        l->oldrows > 1 || utf8StrWidth(l->prompt, l->plen) >= l->cols)
        refreshMultiLine(l,flags);
    else
        refreshSingleLine(l,flags);
    linenoiseEndUpdate();
}

/* Utility function to avoid specifying REFRESH_ALL all the times. */
static void refreshLine(struct linenoiseState *l) {
    refreshLineWithFlags(l,REFRESH_ALL);
}

/* Hide the current line, when using the multiplexing API. */
void linenoiseHide(struct linenoiseState *l) {
    refreshLineWithFlags(l,REFRESH_CLEAN);
}

/* Show the current line, when using the multiplexing API. */
void linenoiseShow(struct linenoiseState *l) {
    if (l->in_completion) {
        refreshLineWithCompletion(l,REFRESH_WRITE);
    } else {
        refreshLineWithFlags(l,REFRESH_WRITE);
    }
}

/* Clear the live nonblocking edit buffer and redraw the prompt/status.  This is
 * used by clients that want Ctrl+C to cancel the current edit without tearing
 * down the line editor. */
void linenoiseEditClear(struct linenoiseState *l) {
    /* Cancelling the edit cannot return the input fd to the parser. */
    l->pending_key_len = 0;
    l->paste_len = l->paste_match = 0;
    l->paste_active = l->paste_overflowed = 0;
    l->buf[0] = '\0';
    l->len = 0;
    l->pos = 0;
    l->oldpos = 0;
    l->history_index = 0;
    endCompletion(l);
    linenoiseFoldClear(l);
    refreshLine(l);
}

/* Grow the editing buffer if this state owns a growable buffer. Only the
 * blocking linenoise() API sets buflen_max: the multiplexing API still uses
 * the caller-provided fixed buffer. */
static int linenoiseEditGrow(struct linenoiseState *l, size_t needed) {
    size_t newlen;
    char *newbuf;

    if (needed <= l->buflen) return 0;

    /* buflen_max is zero when the caller provided a fixed buffer, as in the
     * multiplexing API: in that case there is nothing we can grow. */
    if (l->buflen_max == 0 || needed > l->buflen_max) return -1;

    /* Grow exponentially, but stop at the configured maximum before the
     * doubling would overflow or go past it. */
    newlen = l->buflen ? l->buflen : 16;
    while (newlen < needed) {
        if (newlen > l->buflen_max/2) {
            newlen = l->buflen_max;
            break;
        }
        newlen *= 2;
    }
    if (newlen < needed || newlen == SIZE_MAX) return -1;

    /* Allocate one extra byte for the nul terminator. */
    newbuf = realloc(l->buf,newlen+1);
    if (newbuf == NULL) return -1;
    l->buf = newbuf;
    l->buflen = newlen;
    return 0;
}

/* Insert bytes into l->buf without repainting the prompt. The paste path uses
 * this to first store the real pasted bytes, then mark their range as folded,
 * and only then refresh so raw pasted newlines are never printed directly. */
static int linenoiseEditInsertNoRefresh(struct linenoiseState *l, const char *c, size_t clen) {
    size_t insert_pos = l->pos;

    if (clen > SIZE_MAX-l->len || linenoiseEditGrow(l,l->len+clen) == -1)
        return -1;

    if (l->len != l->pos)
        memmove(l->buf+l->pos+clen,l->buf+l->pos,l->len-l->pos);
    memcpy(l->buf+l->pos,c,clen);
    l->pos += clen;
    l->len += clen;
    l->buf[l->len] = '\0';
    linenoiseAdjustFoldsAfterInsert(l,insert_pos,clen);
    return 0;
}

/* Insert the character(s) 'c' of length 'clen' at cursor current position.
 * This handles both single-byte ASCII and multi-byte UTF-8 sequences.
 *
 * On error writing to the terminal -1 is returned, otherwise 0. */
int linenoiseEditInsert(struct linenoiseState *l, const char *c, size_t clen) {
    if (l->len == l->pos) {
        int needs_refresh = memchr(c, '\n', clen) != NULL ||
                             memchr(c, '\r', clen) != NULL;

        if (linenoiseEditInsertNoRefresh(l,c,clen) == -1) return 0;
        if (!needs_refresh && !mlmode && !linenoiseStatusActive(l) &&
            !l->oldstatusrows && !hintsCallback &&
            (maskmode || l->fold_count == 0))
        {
            size_t bufwidth = utf8StrWidth(l->buf,l->len);
            if (utf8StrWidth(l->prompt,l->plen)+bufwidth < l->cols) {
                /* Avoid a full update of the line in the trivial case:
                 * single-width char, no hints, fits in one line. */
                if (maskmode == 1) {
                    if (linenoiseWrite(l->ofd,"*",1) == -1) return -1;
                } else {
                    if (linenoiseWrite(l->ofd,c,clen) == -1) return -1;
                }
                return 0;
            }
        }
        refreshLine(l);
    } else {
        if (linenoiseEditInsertNoRefresh(l,c,clen) == -1) return 0;
        refreshLine(l);
    }
    return 0;
}

size_t linenoiseEditQueuedInput(struct linenoiseState *l) {
    return l->input.len - l->input.pos;
}

int linenoiseEditQueueInput(struct linenoiseState *l, const char *buf, size_t len) {
    if (len == 0) return 0;
    if (len > l->input.cap - l->input.len) {
        size_t rem = linenoiseEditQueuedInput(l);
        if (len > SIZE_MAX - rem) { errno = ENOMEM; return -1; }
        if (l->input.pos && rem)
            memmove(l->input.data, l->input.data + l->input.pos, rem);
        l->input.len = rem;
        l->input.pos = 0;
        if (rem + len > l->input.cap / 2) {
            size_t cap = rem+len;
            if (cap < 64) cap = 128;
            else if (cap <= SIZE_MAX/2) cap *= 2;
            char *p = realloc(l->input.data, cap);
            if (!p) return -1;
            l->input.data = p;
            l->input.cap = cap;
        }
    }
    memcpy(l->input.data + l->input.len, buf, len);
    l->input.len += len;
    return 0;
}

/* Set the optional status footer rendered by the multiplexed editor.  The
 * footer is owned by linenoise and redrawn as one or more terminal rows below
 * the editable prompt.  start_escape/end_escape are emitted around each padded
 * status row, so callers can pass "\x1b[7m" and "\x1b[0m" for an inverted
 * status bar without leaking attributes into the prompt. */
int linenoiseEditSetStatus(struct linenoiseState *l, const char *status,
                           const char *start_escape, const char *end_escape) {
    if (!status) status="";
    if (!start_escape) start_escape="";
    if (!end_escape) end_escape="";
    size_t n=strlen(status)+1;
    /* Reuse the status buffer while the surrounding terminal style is fixed. */
    if (l->status && n>1 && n<=l->status_cap &&
        !strcmp(start_escape,l->status_start ? l->status_start : "") &&
        !strcmp(end_escape,l->status_end ? l->status_end : "")) {
        memmove(l->status,status,n);
        return 0;
    }
    size_t cap=n>1 ? (n<128 ? 128 : n) : 0;
    char *s=cap ? malloc(cap) : NULL;
    char *a=*start_escape ? strdup(start_escape) : NULL;
    char *b=*end_escape ? strdup(end_escape) : NULL;
    if ((cap && !s) || (*start_escape && !a) || (*end_escape && !b)) {
        free(s); free(a); free(b);
        return -1;
    }
    if (s) memcpy(s,status,n);
    free(l->status); free(l->status_start); free(l->status_end);
    l->status=s; l->status_cap=cap;
    l->status_start=a; l->status_end=b;
    return 0;
}

void linenoiseEditSetLayoutCallback(struct linenoiseState *l,
                                    linenoiseLayoutCallback *fn,
                                    void *privdata) {
    l->layout_callback = fn;
    l->layout_privdata = privdata;
}

static int linenoiseReadByte(struct linenoiseState *l, char *c) {
    if (l->input.pos < l->input.len) {
        *c = l->input.data[l->input.pos++];
        if (l->input.pos == l->input.len) {
            l->input.pos = 0;
            l->input.len = 0;
        }
        return 1;
    }
    if (l->queued_only) { errno = EAGAIN; return -1; }
    return (int)read(l->ifd, c, 1);
}

/* Move cursor on the left. Moves by one UTF-8 character, not byte. */
void linenoiseEditMoveLeft(struct linenoiseState *l) {
    if (l->pos > 0) {
        l->pos -= linenoiseEditPrevLen(l, l->pos);
        refreshLine(l);
    }
}

/* Move cursor on the right. Moves by one UTF-8 character, not byte. */
void linenoiseEditMoveRight(struct linenoiseState *l) {
    if (l->pos != l->len) {
        l->pos += linenoiseEditNextLen(l, l->pos);
        refreshLine(l);
    }
}

/* Move cursor to the start of the line. */
void linenoiseEditMoveHome(struct linenoiseState *l) {
    if (l->pos != 0) {
        l->pos = 0;
        refreshLine(l);
    }
}

/* Move cursor to the end of the line. */
void linenoiseEditMoveEnd(struct linenoiseState *l) {
    if (l->pos != l->len) {
        l->pos = l->len;
        refreshLine(l);
    }
}

/* Substitute the currently edited line with the next or previous history
 * entry as specified by 'dir'. */
#define LINENOISE_HISTORY_NEXT 0
#define LINENOISE_HISTORY_PREV 1
void linenoiseEditHistoryNext(struct linenoiseState *l, int dir) {
    /* Keep the draft private. Enqueuing a command while the editor is
     * active must never make Return remove a real history entry. */
    int idx = l->history_index;
    if (dir == LINENOISE_HISTORY_PREV) {
        if (idx >= history_len) return;
        if (!idx) {
            char *saved = strdup(l->buf);
            if (!saved) return;
            free(l->draft);
            l->draft = saved;
        }
        idx++;
    } else {
        if (!idx) return;
        idx = idx > history_len ? history_len : idx-1;
    }
    l->history_index = idx;
    const char *src = idx ? history[historySlot(history_len - idx)] : l->draft;
    size_t len = strlen(src);
    if (linenoiseEditGrow(l,len) == -1) {
        len = l->buflen;
        while (len && (src[len] & 0xc0) == 0x80) --len;
    }
    memcpy(l->buf,src,len);
    l->buf[len] = '\0';
    l->len = l->pos = len;
    linenoiseFoldClear(l);
    struct linenoiseFold f;
    if (linenoiseBuildHistoryFold(l,&f)) linenoiseFoldAdd(l,f.start,f.end);
    refreshLine(l);
}

/* Delete the character at the right of the cursor without altering the cursor
 * position. Basically this is what happens with the "Delete" keyboard key.
 * Now handles multi-byte UTF-8 characters. */
void linenoiseEditDelete(struct linenoiseState *l) {
    if (l->len > 0 && l->pos < l->len) {
        size_t clen = linenoiseEditNextLen(l, l->pos);
        linenoiseAdjustFoldsAfterDelete(l,l->pos,clen);
        memmove(l->buf+l->pos, l->buf+l->pos+clen, l->len-l->pos-clen);
        l->len -= clen;
        l->buf[l->len] = '\0';
        refreshLine(l);
    }
}

/* Backspace implementation. Deletes the UTF-8 character before the cursor. */
void linenoiseEditBackspace(struct linenoiseState *l) {
    if (l->pos > 0 && l->len > 0) {
        size_t clen = linenoiseEditPrevLen(l, l->pos);
        linenoiseAdjustFoldsAfterDelete(l,l->pos-clen,clen);
        memmove(l->buf+l->pos-clen, l->buf+l->pos, l->len-l->pos);
        l->pos -= clen;
        l->len -= clen;
        l->buf[l->len] = '\0';
        refreshLine(l);
    }
}

/* Delete the previous word, maintaining the cursor at the start of the
 * current word. Handles UTF-8 by moving character-by-character. */
void linenoiseEditDeletePrevWord(struct linenoiseState *l) {
    size_t old_pos = l->pos;
    size_t diff;

    /* Skip spaces before the word (move backwards by UTF-8 chars). */
    while (l->pos > 0 && l->buf[l->pos-1] == ' ')
        l->pos -= linenoiseEditPrevLen(l, l->pos);
    /* Skip non-space characters (move backwards by UTF-8 chars). */
    while (l->pos > 0 && l->buf[l->pos-1] != ' ')
        l->pos -= linenoiseEditPrevLen(l, l->pos);
    diff = old_pos - l->pos;
    linenoiseAdjustFoldsAfterDelete(l,l->pos,diff);
    memmove(l->buf+l->pos, l->buf+old_pos, l->len-old_pos+1);
    l->len -= diff;
    refreshLine(l);
}

/* This function is part of the multiplexed API of Linenoise, that is used
 * in order to implement the blocking variant of the API but can also be
 * called by the user directly in an event driven program. It will:
 *
 * 1. Initialize the linenoise state passed by the user.
 * 2. Put the terminal in RAW mode.
 * 3. Show the prompt.
 * 4. Return control to the user, that will have to call linenoiseEditFeed()
 *    each time there is some data arriving in the standard input.
 *
 * The user can also call linenoiseEditHide() and linenoiseEditShow() if it
 * is required to show some input arriving asyncronously, without mixing
 * it with the currently edited line.
 *
 * When linenoiseEditFeed() returns non-NULL, the user finished with the
 * line editing session (pressed enter CTRL-D/C): in this case the caller
 * needs to call linenoiseEditStop() to put back the terminal in normal
 * mode. This will not destroy the buffer, as long as the linenoiseState
 * is still valid in the context of the caller.
 *
 * The function returns 0 on success, or -1 if writing to standard output
 * fails. If stdin_fd or stdout_fd are set to -1, the default is to use
 * STDIN_FILENO and STDOUT_FILENO.
 */
int linenoiseEditStart(struct linenoiseState *l, int stdin_fd, int stdout_fd, char *buf, size_t buflen, const char *prompt) {
    if (!buflen) { errno = EINVAL; return -1; }
    *l = (struct linenoiseState){
        .ifd = stdin_fd == -1 ? STDIN_FILENO : stdin_fd,
        .ofd = stdout_fd == -1 ? STDOUT_FILENO : stdout_fd,
        .buf = buf, .buflen = buflen - 1,
        .prompt = prompt, .plen = strlen(prompt), .oldrpos = 1
    };
    buf[0] = '\0';
    l->cols = getColumns(l->ifd,l->ofd);
    if (!isatty(l->ifd) && !getenv("LINENOISE_ASSUME_TTY")) return 0;
    rawmode_output = l->ofd;
    if (enableRawMode(l->ifd) == -1) return -1;
    if (linenoiseWrite(l->ofd,prompt,l->plen) == -1) {
        disableRawMode(l->ifd);
        return -1;
    }
    l->oldrows = 1;
    return 0;
}

/* The event loop owns the descriptor. Consume contiguous queued spans up
 * to ESC. Save a partial terminator across reads. An invalid or oversized
 * paste is drained in full before ordinary key handling resumes. */
static void paste_append(struct linenoiseState *l, const char *s, size_t n, size_t limit) {
    if (!n || l->paste_overflowed) return;
    size_t used = l->paste_len;
    if (used > limit || n > limit-used) goto failed;
    if (used+n > l->paste_cap) {
        size_t cap = used+n < 64 ? 128 : 2*(used+n);
        if (cap > PASTE_MAX_BYTES) cap = PASTE_MAX_BYTES;
        char *p = realloc(l->paste_buf, cap);
        if (!p) goto failed;
        l->paste_buf = p;
        l->paste_cap = cap;
    }
    memcpy(l->paste_buf+used, s, n);
    l->paste_len += n;
    return;
failed:
    l->paste_overflowed = 1;
}

static int linenoiseEditPaste(struct linenoiseState *l) {
    static const char end[] = "\x1b[201~";
    size_t limit = (l->buflen_max ? l->buflen_max : l->buflen) - l->len;
    if (limit > PASTE_MAX_BYTES) limit = PASTE_MAX_BYTES;
    l->paste_active = 1;
    for (;;) {
        if (!l->paste_match && linenoiseEditQueuedInput(l)) {
            const char *p = l->input.data + l->input.pos;
            size_t n = linenoiseEditQueuedInput(l);
            const char *esc = memchr(p, ESC, n);
            if (esc) n = (size_t)(esc-p);
            paste_append(l,p,n,limit);
            l->input.pos += n;
            if (l->input.pos == l->input.len) l->input.pos = l->input.len = 0;
        }
        char c;
        int n = linenoiseReadByte(l,&c);
        if (n != 1) {
            if (n < 0 && errno == EINTR) continue;
            return n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) ? 0 : -1;
        }
        if (c == end[l->paste_match]) {
            if (++l->paste_match == sizeof(end)-1) break;
        } else if (l->paste_match) {
            /* A literal escape is illegal in text, including a false start. */
            l->paste_overflowed = 1;
            l->paste_match = c == ESC;
        } else paste_append(l,&c,1,limit);
    }
    char *buf = l->paste_buf;
    size_t len = l->paste_len, used = 0;
    l->paste_active = 0;
    l->paste_len = l->paste_match = 0;
    if (l->paste_overflowed) {
        l->paste_overflowed = 0;
        goto reject;
    }
    if (!len) return 1;
    /* Validate scalars and normalize CR and CRLF in the same forward pass. */
    for (size_t i = 0; i < len;) {
        uint32_t cp;
        size_t n = linenoiseUtf8Decode(buf+i, len-i, &cp);
        if (!n || (n == 1 && (unsigned char)buf[i] >= 128)) goto reject;
        if (cp == '\r') {
            buf[used++] = '\n';
            i += 1 + (i+1 < len && buf[i+1] == '\n');
            continue;
        }
        if ((cp < 32 && cp != '\n' && cp != '\t') || (cp >= 127 && cp < 160)) goto reject;
        if (used != i) memmove(buf+used,buf+i,n);
        used += n;
        i += n;
    }
    int fold = !maskmode && shouldFoldText(buf,used);
    if (fold && l->fold_count == LINENOISE_MAX_FOLDS) goto reject;
    size_t start = l->pos;
    if (linenoiseEditInsertNoRefresh(l,buf,used)) goto reject;
    if (fold) linenoiseFoldAdd(l,start,start+used);
    refreshLine(l);
    return 1;
reject:
    linenoiseBeep();
    return 1;
}

char *linenoiseEditMore = "If you see this, you are misusing the API: when linenoiseEditFeed() is called, if it returns linenoiseEditMore the user is yet editing the line. See the README file for more information.";

/* This function is part of the multiplexed API of linenoise, see the top
 * comment on linenoiseEditStart() for more information. Call this function
 * each time there is some data to read from the standard input file
 * descriptor. In the case of blocking operations, this function can just be
 * called in a loop, and block.
 *
 * The function returns linenoiseEditMore to signal that line editing is still
 * in progress, that is, the user didn't yet pressed enter / CTRL-D. Otherwise
 * the function returns the pointer to the heap-allocated buffer with the
 * edited line, that the user should free with linenoiseFree().
 *
 * On special conditions, NULL is returned and errno is populated:
 *
 * EAGAIN if the user pressed Ctrl-C
 * ENOENT if the user pressed Ctrl-D
 *
 * Some other errno: I/O error.
 */
char *linenoiseEditFeed(struct linenoiseState *l) {
    /* Not a TTY, pass control to line reading without character
     * count limits. */
    if (!l->queued_only && !rawmode && !getenv("LINENOISE_ASSUME_TTY")) return linenoiseNoTTY();

    char c;
    int nread;
    char seq[32] = {0};
    size_t seq_len = 0;

    if (l->paste_active)
        return linenoiseEditPaste(l) < 0 ? NULL : linenoiseEditMore;

    do { nread = linenoiseReadByte(l, &c); } while (nread < 0 && errno == EINTR);
    if (nread < 0) {
        return (errno == EAGAIN || errno == EWOULDBLOCK) ? linenoiseEditMore : NULL;
    } else if (nread == 0) {
        return NULL;
    }

    /* Resolve completion on the first byte of a key, including UTF-8. An ESC
     * cancels the preview immediately but can still begin a navigation key. */
    if (!l->pending_key_len && (l->in_completion || (c == '\t' && completionCallback))) {
        int next = completeLine(l, c);
        if (!next && c != ESC) return linenoiseEditMore;
        if (next) c = (char)next;
    }

    /* Packet boundaries are unrelated to characters or keys. Keep incomplete
     * input in the editor, rather than blocking the application's event loop. */
    if (l->pending_key_len && l->pending_key[0] != ESC) {
        if (((unsigned char)c & 0xc0) != 0x80) {
            l->pending_key_len = 0;
            if (linenoiseEditInsert(l, "\xef\xbf\xbd", 3)) return NULL;
        } else {
            l->pending_key[l->pending_key_len++] = c;
            uint32_t cp;
            size_t n = linenoiseUtf8Decode(l->pending_key, l->pending_key_len, &cp);
            if (!n) return linenoiseEditMore;
            l->pending_key_len = 0;
            if (linenoiseEditInsert(l, n == 1 ? "\xef\xbf\xbd" : l->pending_key, n == 1 ? 3 : n))
                return NULL;
            return linenoiseEditMore;
        }
    }
    if (l->pending_key_len) {
        if (l->pending_key_len == 1 && c != '[' && c != 'O') {
            l->pending_key_len = 0; /* Preserve the character after a lone ESC. */
        } else {
            l->pending_key[l->pending_key_len++] = c;
            if (l->pending_key_len > 2 && c >= '@' && c <= '~') {
                seq_len = l->pending_key_len - 1;
                memcpy(seq, l->pending_key + 1, seq_len);
                l->pending_key_len = 0;
                c = ESC;
            } else {
                if (l->pending_key_len == sizeof(l->pending_key)) l->pending_key_len = 0;
                return linenoiseEditMore;
            }
        }
    }
    if (!seq_len && (c == ESC || (unsigned char)c >= 0xc2)) {
        if ((unsigned char)c > 0xf4) {
            if (linenoiseEditInsert(l, "\xef\xbf\xbd", 3)) return NULL;
        } else {
            l->pending_key[0] = c;
            l->pending_key_len = 1;
        }
        return linenoiseEditMore;
    }

    switch(c) {
    case ENTER:    /* enter */
        if (mlmode) linenoiseEditMoveEnd(l);
        if (hintsCallback) {
            /* Force a refresh without hints to leave the previous
             * line as the user typed it after a newline. */
            linenoiseHintsCallback *hc = hintsCallback;
            hintsCallback = NULL;
            refreshLine(l);
            hintsCallback = hc;
        }
        return strdup(l->buf);
    case CTRL_C:     /* ctrl-c */
        errno = EAGAIN;
        return NULL;
    case BACKSPACE:   /* backspace */
    case 8:     /* ctrl-h */
        linenoiseEditBackspace(l);
        break;
    case CTRL_D:     /* ctrl-d, remove char at right of cursor, or if the
                        line is empty, act as end-of-file. */
        if (l->len > 0) {
            linenoiseEditDelete(l);
        } else {
            errno = ENOENT;
            return NULL;
        }
        break;
    case CTRL_T:    /* ctrl-t, swaps current character with previous. */
        /* Handle UTF-8: swap the two UTF-8 characters around cursor. */
        if (l->pos > 0 && l->pos < l->len) {
            char tmp[32];
            size_t prevlen = linenoiseEditPrevLen(l, l->pos);
            size_t currlen = linenoiseEditNextLen(l, l->pos);
            size_t prevstart = l->pos - prevlen;
            if (prevlen > sizeof(tmp) || currlen > sizeof(tmp)) break;
            if (linenoiseRangeOverlapsFold(l,prevstart,prevlen+currlen)) {
                linenoiseBeep();
                break;
            }
            /* Copy current char to tmp, move previous char right, paste tmp. */
            memcpy(tmp, l->buf + l->pos, currlen);
            memmove(l->buf + prevstart + currlen, l->buf + prevstart, prevlen);
            memcpy(l->buf + prevstart, tmp, currlen);
            if (l->pos + currlen <= l->len) l->pos += currlen;
            refreshLine(l);
        }
        break;
    case CTRL_B:     /* ctrl-b */
        linenoiseEditMoveLeft(l);
        break;
    case CTRL_F:     /* ctrl-f */
        linenoiseEditMoveRight(l);
        break;
    case CTRL_P:    /* ctrl-p */
        linenoiseEditHistoryNext(l, LINENOISE_HISTORY_PREV);
        break;
    case CTRL_N:    /* ctrl-n */
        linenoiseEditHistoryNext(l, LINENOISE_HISTORY_NEXT);
        break;
    case ESC:    /* escape sequence */
        if (seq[0] == '[' || seq[0] == 'O') {
            if (seq_len == 3 && !memcmp(seq, "[3~", 3)) {
                linenoiseEditDelete(l);
            } else if (seq_len == 5 && !memcmp(seq, "[200~", 5)) {
                if (linenoiseEditPaste(l) < 0) return NULL;
            } else {
                switch(seq[seq_len - 1]) {
                case 'A': /* Up */
                    linenoiseEditHistoryNext(l, LINENOISE_HISTORY_PREV);
                    break;
                case 'B': /* Down */
                    linenoiseEditHistoryNext(l, LINENOISE_HISTORY_NEXT);
                    break;
                case 'C': /* Right */
                    linenoiseEditMoveRight(l);
                    break;
                case 'D': /* Left */
                    linenoiseEditMoveLeft(l);
                    break;
                case 'H': /* Home */
                    linenoiseEditMoveHome(l);
                    break;
                case 'F': /* End*/
                    linenoiseEditMoveEnd(l);
                    break;
                }
            }
        }

        break;
    default:
        if ((unsigned char)c >= 0x80) {
            if (linenoiseEditInsert(l, "\xef\xbf\xbd", 3)) return NULL;
        } else if ((unsigned char)c >= 32 && linenoiseEditInsert(l, &c, 1)) return NULL;
        break;
    case CTRL_U: /* Ctrl+u, delete the whole line. */
        l->buf[0] = '\0';
        l->pos = l->len = 0;
        linenoiseFoldClear(l);
        refreshLine(l);
        break;
    case CTRL_K: /* Ctrl+k, delete from current to end of line. */
        linenoiseAdjustFoldsAfterDelete(l,l->pos,l->len-l->pos);
        l->buf[l->pos] = '\0';
        l->len = l->pos;
        refreshLine(l);
        break;
    case CTRL_A: /* Ctrl+a, go to the start of the line */
        linenoiseEditMoveHome(l);
        break;
    case CTRL_E: /* ctrl+e, go to the end of the line */
        linenoiseEditMoveEnd(l);
        break;
    case CTRL_L: /* ctrl+l, clear screen */
        linenoiseClearScreen();
        refreshLine(l);
        break;
    case CTRL_W: /* ctrl+w, delete previous word */
        linenoiseEditDeletePrevWord(l);
        break;
    }
    return linenoiseEditMore;
}

char *linenoiseEditFeedByte(struct linenoiseState *l, char c) {
    if (linenoiseEditQueueInput(l, &c, 1) == -1) {
        errno = ENOMEM;
        return NULL;
    }
    int owner = l->queued_only;
    l->queued_only = 1;
    char *result = linenoiseEditFeed(l);
    l->queued_only = owner;
    return result;
}

/* This is part of the multiplexed linenoise API. See linenoiseEditStart()
 * for more information. This function is called when linenoiseEditFeed()
 * returns something different than NULL. At this point the user input
 * is in the buffer, and we can restore the terminal in normal mode. */
void linenoiseEditStop(struct linenoiseState *l) {
    int had_status = l->oldstatusrows != 0;
    int had_prompt = l->oldrows != 0 || l->oldstatusrows != 0;
    if ((isatty(l->ifd) || getenv("LINENOISE_ASSUME_TTY")) && had_status) {
        char seq[64];
        int down = (int)(l->oldrows + l->oldstatusrows) - l->oldrpos;
        if (down > 0) {
            int n = snprintf(seq, sizeof(seq), "\x1b[%dB", down);
            if (n > 0 && (size_t)n < sizeof(seq)) {
                if (write(l->ofd, seq, (size_t)n) == -1) {}
            }
        }
        if (write(l->ofd, "\r\x1b[0K", 5) == -1) {}
    }
    endCompletion(l);
    free(l->render);
    l->render=NULL;
    l->render_cap=l->status_cap=0;
    free(l->draft);
    l->draft = NULL;
    free(l->input.data);
    free(l->paste_buf);
    l->paste_buf = NULL;
    l->paste_len = l->paste_cap = l->paste_match = 0;
    l->paste_active = l->paste_overflowed = 0;
    l->pending_key_len = 0;
    l->input = (struct linenoiseInput){0};
    free(l->status);
    free(l->status_start);
    free(l->status_end);
    l->status = NULL;
    l->status_start = NULL;
    l->status_end = NULL;
    l->oldstatusrows = 0;
    if (!isatty(l->ifd) && !getenv("LINENOISE_ASSUME_TTY")) return;
    disableRawMode(l->ifd);
    if (!had_status && had_prompt) printf("\n");
}

/* This just implements a blocking loop for the multiplexed API.
 * In many applications that are not event-drivern, we can just call
 * the blocking linenoise API, wait for the user to complete the editing
 * and return the buffer. This wrapper owns l.buf, so it can let the edit
 * state grow it dynamically for large pasted input. */
static char *linenoiseBlockingEdit(int stdin_fd, int stdout_fd, const char *prompt)
{
    struct linenoiseState l;
    char *buf = malloc(LINENOISE_INITIAL_BUFLEN);
    char *res;

    if (buf == NULL) {
        errno = ENOMEM;
        return NULL;
    }

    if (linenoiseEditStart(&l,stdin_fd,stdout_fd,buf,
                           LINENOISE_INITIAL_BUFLEN,prompt) == -1)
    {
        free(buf);
        return NULL;
    }
    l.buflen_max = LINENOISE_MAX_LINE;
    while((res = linenoiseEditFeed(&l)) == linenoiseEditMore);
    linenoiseEditStop(&l);
    free(l.buf);
    return res;
}

/* This special mode is used by linenoise in order to print scan codes
 * on screen for debugging / development purposes. It is implemented
 * by the linenoise_example program using the --keycodes option. */
void linenoisePrintKeyCodes(void) {
    char quit[4];

    printf("Linenoise key codes debugging mode.\n"
            "Press keys to see scan codes. Type 'quit' at any time to exit.\n");
    rawmode_output = STDOUT_FILENO;
    if (enableRawMode(STDIN_FILENO) == -1) return;
    memset(quit,' ',4);
    while(1) {
        char c;
        int nread;

        nread = read(STDIN_FILENO,&c,1);
        if (nread < 0 && errno == EINTR) continue;
        if (nread <= 0) break;
        memmove(quit,quit+1,sizeof(quit)-1); /* shift string to left. */
        quit[sizeof(quit)-1] = c; /* Insert current char on the right. */
        if (memcmp(quit,"quit",sizeof(quit)) == 0) break;

        printf("'%c' %02x (%d) (type quit to exit)\n",
            isprint((unsigned char)c) ? c : '?', (unsigned char)c, (unsigned char)c);
        printf("\r"); /* Go left edge manually, we are in raw mode. */
        fflush(stdout);
    }
    disableRawMode(STDIN_FILENO);
}

/* Read a newline-terminated record from fp with no fixed-size stack buffer.
 * Used for non-tty input, unsupported terminals, and history loading. */
static char *linenoiseReadLine(FILE *fp, int *err) {
    char *line = NULL;
    size_t cap = 0;
    ssize_t n = getline(&line, &cap, fp);
    if (err) *err = n < 0 && !feof(fp);
    if (n < 0) { free(line); return NULL; }
    if (n && line[n-1] == '\n') line[n-1] = '\0';
    return line;
}

/* This function is called when linenoise() is called with the standard
 * input file descriptor not attached to a TTY. So for example when the
 * program using linenoise is called in pipe or with a file redirected
 * to its standard input. In this case, we want to be able to return the
 * line regardless of its length. */
static char *linenoiseNoTTY(void) {
    return linenoiseReadLine(stdin,NULL);
}

/* The high level function that is the main API of the linenoise library.
 * This function checks if the terminal has basic capabilities, just checking
 * for a blacklist of stupid terminals, and later either calls the line
 * editing function or uses a simple line reader so that you will be able
 * to type something even in the most desperate of the conditions. */
char *linenoise(const char *prompt) {
    if (!isatty(STDIN_FILENO) && !getenv("LINENOISE_ASSUME_TTY")) {
        /* Not a tty: read from file / pipe. In this mode we don't want any
         * limit to the line size, so we call a function to handle that. */
        return linenoiseNoTTY();
    }

    if (isUnsupportedTerm()) {
        char *retval;
        size_t len;

        printf("%s",prompt);
        fflush(stdout);
        retval = linenoiseNoTTY();
        if (retval == NULL) return NULL;
        len = strlen(retval);
        while(len && retval[len-1] == '\r') {
            len--;
            retval[len] = '\0';
        }
        return retval;
    } else {
        return linenoiseBlockingEdit(STDIN_FILENO,STDOUT_FILENO,prompt);
    }
}

/* This is just a wrapper the user may want to call in order to make sure
 * the linenoise returned buffer is freed with the same allocator it was
 * created with. Useful when the main program is using an alternative
 * allocator. */
void linenoiseFree(void *ptr) {
    if (ptr == linenoiseEditMore) return; // Protect from API misuse.
    free(ptr);
}

/* ================================ History ================================= */

static void linenoiseAtExit(void) {
    disableRawMode(rawmode_input);
    for (int i=0; i<history_len; ++i) free(history[historySlot(i)]);
    free(history);
    free(terminal_update.text);
}

/* A bounded ring. Only changing its capacity moves existing entries. */
int linenoiseHistoryAdd(const char *line) {
    if (history_len && !strcmp(history[historySlot(history_len-1)], line)) return 0;
    if (!history) {
        history = calloc(history_max_len, sizeof(*history));
        if (!history) return 0;
    }
    char *copy = strdup(line);
    if (!copy) return 0;
    if (history_len < history_max_len) {
        history[historySlot(history_len++)] = copy;
    } else {
        free(history[history_start]);
        history[history_start] = copy;
        history_start = historySlot(1);
    }
    return 1;
}

int linenoiseHistorySetMaxLen(int len) {
    if (len < 1) return 0;
    if (history && len != history_max_len) {
        char **ring = calloc(len, sizeof(*ring));
        if (!ring) return 0;
        int skip = history_len > len ? history_len - len : 0;
        for (int i=0; i<skip; i++) free(history[historySlot(i)]);
        for (int i=skip; i<history_len; i++) ring[i-skip] = history[historySlot(i)];
        free(history);
        history = ring;
        history_len -= skip;
        history_start = 0;
    }
    history_max_len = len;
    return 1;
}

/* Save the history in the specified file. On success 0 is returned
 * otherwise -1 is returned. */
int linenoiseHistorySave(const char *filename) {
    mode_t old_umask = umask(S_IXUSR|S_IRWXG|S_IRWXO);
    FILE *fp;
    int j;

    fp = fopen(filename,"w");
    umask(old_umask);
    if (fp == NULL) return -1;
    fchmod(fileno(fp),S_IRUSR|S_IWUSR);
    for (j = 0; j < history_len; j++) {
        char *p = history[historySlot(j)];
        /* Keep the history file newline-separated: embedded newlines in an
         * entry are stored as CR and converted back by linenoiseHistoryLoad(). */
        while (*p) {
            fputc(*p == '\n' ? '\r' : *p, fp);
            p++;
        }
        fputc('\n', fp);
    }
    int error = ferror(fp);
    return fclose(fp) == 0 && !error ? 0 : -1;
}

/* Load the history from the specified file. If the file does not exist
 * zero is returned and no operation is performed.
 *
 * If the file exists and the operation succeeded 0 is returned, otherwise
 * on error -1 is returned. */
int linenoiseHistoryLoad(const char *filename) {
    FILE *fp = fopen(filename,"r");
    char *buf;
    int err = 0;

    if (fp == NULL) return errno == ENOENT ? 0 : -1;

    while ((buf = linenoiseReadLine(fp,&err)) != NULL) {
        size_t j;

        /* Rebuild embedded newlines that were saved as CR. */
        for (j = 0; buf[j]; j++) {
            if (buf[j] == '\r') buf[j] = '\n';
        }
        linenoiseHistoryAdd(buf);
        free(buf);
    }
    if (err || ferror(fp)) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}
