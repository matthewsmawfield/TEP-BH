#!/usr/bin/env node

const fs = require('fs');
const path = require('path');
const { createManuscriptContext, injectPlaceholders } = require('./manuscript-data.js');

class HTMLToMarkdownConverter {
    decodeEntities(text) {
        const named = {
            amp: '&', lt: '<', gt: '>', quot: '"', apos: "'",
            nbsp: ' ', thinsp: ' ', ensp: ' ', emsp: ' ',
            mdash: '—', ndash: '–', minus: '−',
            lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”',
            sbquo: '‚', bdquo: '„', hellip: '…', sect: '§', deg: '°',
            bull: '•', middot: '·', dagger: '†', Dagger: '‡', permil: '‰',
            plusmn: '±', times: '×', divide: '÷',
            ne: '≠', le: '≤', ge: '≥', sim: '∼', approx: '≈', asymp: '≈', equiv: '≡',
            prop: '∝', varpi: 'ϖ', gg: '≫', ll: '≪', gsim: '≳', lsim: '≲',
            infin: '∞', radic: '√', sup1: '¹', sup2: '²', sup3: '³',
            prime: '′', Prime: '″', sum: '∑', prod: '∏', part: '∂', nabla: '∇',
            int: '∫', forall: '∀', exist: '∃', empty: '∅', isin: '∈', notin: '∉',
            perp: '⊥', oplus: '⊕', otimes: '⊗', Box: '□',
            sup: '⊃', sub: '⊂', supe: '⊇', sube: '⊆', cap: '∩', cup: '∪',
            wedge: '∧', vee: '∨', odot: '⊙', sdot: '⋅', circ: '∘', ell: 'ℓ',
            hbar: 'ħ', micro: 'µ', pm: '±', oint: '∮', Oscr: '𝒪',
            rarr: '→', larr: '←', harr: '↔', rArr: '⇒', lArr: '⇐', hArr: '⇔',
            alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', zeta: 'ζ',
            eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ',
            nu: 'ν', xi: 'ξ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ',
            upsilon: 'υ', phi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω',
            Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ',
            Pi: 'Π', Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
            vartheta: 'ϑ', thetasym: 'ϑ', varphi: 'ϕ',
            aacute: 'á', Aacute: 'Á', agrave: 'à', Agrave: 'À', acirc: 'â', Acirc: 'Â', auml: 'ä', Auml: 'Ä', atilde: 'ã', Atilde: 'Ã', aring: 'å', Aring: 'Å',
            eacute: 'é', Eacute: 'É', egrave: 'è', Egrave: 'È', ecirc: 'ê', Ecirc: 'Ê', euml: 'ë', Euml: 'Ë',
            iacute: 'í', Iacute: 'Í', igrave: 'ì', Igrave: 'Ì', icirc: 'î', Icirc: 'Î', iuml: 'ï', Iuml: 'Ï',
            oacute: 'ó', Oacute: 'Ó', ograve: 'ò', Ograve: 'Ò', ocirc: 'ô', Ocirc: 'Ô', ouml: 'ö', Ouml: 'Ö', otilde: 'õ', Otilde: 'Õ',
            uacute: 'ú', Uacute: 'Ú', ugrave: 'ù', Ugrave: 'Ù', ucirc: 'û', Ucirc: 'Û', uuml: 'ü', Uuml: 'Ü',
            yacute: 'ý', Yacute: 'Ý', yuml: 'ÿ',
            ccedil: 'ç', Ccedil: 'Ç', ntilde: 'ñ', Ntilde: 'Ñ', nacute: 'ń', Nacute: 'Ń',
            scaron: 'š', Scaron: 'Š', ccaron: 'č', Ccaron: 'Č', rcaron: 'ř', Rcaron: 'Ř', zcaron: 'ž', Zcaron: 'Ž',
            oslash: 'ø', Oslash: 'Ø', aelig: 'æ', AElig: 'Æ', szlig: 'ß',
            check: '✔', cross: '✘'
        };
        return text
            .replace(/&([a-zA-Z]+);/g, (match, name) => named[name] !== undefined ? named[name] : match)
            .replace(/&#(\d+);/g, (match, num) => {
                try { return String.fromCodePoint(Number(num)); } catch(e) { return match; }
            })
            .replace(/&#x([0-9a-fA-F]+);/g, (match, hex) => {
                try { return String.fromCodePoint(parseInt(hex, 16)); } catch(e) { return match; }
            });
    }

    cleanInline(html) {
        return this.decodeEntities(html)
            .replace(/<(strong|b)[^>]*>([\s\S]*?)<\/(strong|b)>/gi, '**$2**')
            .replace(/<(em|i)[^>]*>([\s\S]*?)<\/(em|i)>/gi, '*$2*')
            .replace(/<code[^>]*>([\s\S]*?)<\/code>/gi, '`$1`')
            .replace(/<sub[^>]*>([\s\S]*?)<\/sub>/gi, '<sub>$1</sub>')
            .replace(/<sup[^>]*>([\s\S]*?)<\/sup>/gi, '<sup>$1</sup>')
            .replace(/<\/?(?!sub|sup)[a-zA-Z][^>]*>/g, '')
            .replace(/\s+/g, ' ')
            .trim();
    }

    tableToMarkdown(tableHtml) {
        const rows = [];
        const rowRegex = /<tr[^>]*>([\s\S]*?)<\/tr>/gi;
        let rowMatch;
        while ((rowMatch = rowRegex.exec(tableHtml))) {
            const cells = [];
            const cellRegex = /<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/gi;
            let cellMatch;
            while ((cellMatch = cellRegex.exec(rowMatch[1]))) {
                cells.push(this.cleanInline(cellMatch[1]).replace(/\|/g, '\\|'));
            }
            if (cells.length) rows.push(cells);
        }
        if (!rows.length) return '';
        const width = rows[0].length;
        const format = (row) => `| ${Array.from({ length: width }, (_, i) => row[i] || '').join(' | ')} |`;
        return `\n\n${format(rows[0])}\n| ${Array.from({ length: width }, () => '---').join(' | ')} |\n${rows.slice(1).map(format).join('\n')}\n\n`;
    }

    htmlToMarkdown(html) {
        // Extract <pre> blocks before entity decoding so '<' inside code is preserved.
        const codeBlocks = [];
        html = html.replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, (match, content) => {
            const inner = content.replace(/<[^>]+>/g, '');
            codeBlocks.push(this.decodeEntities(inner).replace(/\n+$/g, ''));
            return `\n\n@@CODE_BLOCK_${codeBlocks.length - 1}@@\n\n`;
        });

        let text = this.decodeEntities(html);

        // Protect all math content ($...$ and $$...$$) before ANY HTML processing.
        // LaTeX math may contain '<' and '>' characters that would otherwise be
        // misinterpreted as HTML tags by the conversion regexes.
        const mathBlocks = [];
        text = text.replace(/(?<!\\)(\$\$?)([^$\n]+?)\1/g, (match, delim, math) => {
            const key = `__MATH_${mathBlocks.length}__`;
            mathBlocks.push(math);
            return `${delim}${key}${delim}`;
        });

        text = text
            .replace(/<svg[^>]*>[\s\S]*?<\/svg>/gi, '')
            .replace(/<table[^>]*>[\s\S]*?<\/table>/gi, (match) => this.tableToMarkdown(match))
            .replace(/<h1[^>]*>([\s\S]*?)<\/h1>/gi, '\n# $1\n\n')
            .replace(/<h2[^>]*>([\s\S]*?)<\/h2>/gi, '\n## $1\n\n')
            .replace(/<h3[^>]*>([\s\S]*?)<\/h3>/gi, '\n### $1\n\n')
            .replace(/<h4[^>]*>([\s\S]*?)<\/h4>/gi, '\n#### $1\n\n')
            .replace(/<h5[^>]*>([\s\S]*?)<\/h5>/gi, '\n##### $1\n\n')
            .replace(/<h6[^>]*>([\s\S]*?)<\/h6>/gi, '\n###### $1\n\n')
            .replace(/\s*<figcaption[^>]*>([\s\S]*?)<\/figcaption>\s*/gi, '\n\n$1\n\n')
            .replace(/<img[^>]+>/gi, (tag) => {
                const src = (tag.match(/src=["']([^"']+)["']/i) || [])[1];
                const alt = (tag.match(/alt=["']([^"]*)["']/i) || [])[1] || '';
                return src ? `\n\n![${alt}](${src})\n\n` : '';
            })
            .replace(/<blockquote[^>]*>\s*<p\b[^>]*>([\s\S]*?)<\/p>\s*<\/blockquote>/gi, '\n> $1\n\n')
            .replace(/<p\b[^>]*>([\s\S]*?)<\/p>/gi, '\n\n$1\n\n')
            .replace(/<li[^>]*>([\s\S]*?)<\/li>/gi, '\n- $1')
            .replace(/<\/?ul[^>]*>/gi, '\n')
            .replace(/<(strong|b)[^>]*>([\s\S]*?)<\/(strong|b)>/gi, '**$2**')
            .replace(/<(em|i)[^>]*>([\s\S]*?)<\/(em|i)>/gi, '*$2*')
            .replace(/<code[^>]*>([\s\S]*?)<\/code>/gi, '`$1`')
            .replace(/<sub[^>]*>([\s\S]*?)<\/sub>/gi, '<sub>$1</sub>')
            .replace(/<sup[^>]*>([\s\S]*?)<\/sup>/gi, '<sup>$1</sup>')
            .replace(/<\/?div[^>]*>/gi, '\n')
            .replace(/<\/?section[^>]*>/gi, '\n')
            .replace(/<\/?(?!sub|sup)[a-zA-Z][^>]*>/g, '')
            .replace(/^[ \t]+/gm, '')
            .replace(/[ \t]+$/gm, '')
            .replace(/\n{3,}/g, '\n\n')
            .trim();

        // Restore math content
        text = text.replace(/(\$\$?)__MATH_(\d+)__\1/g, (match, delim, idx) => {
            return `${delim}${this.decodeEntities(mathBlocks[idx])}${delim}`;
        });

        text = text.replace(/@@CODE_BLOCK_(\d+)@@/g, (match, idx) => {
            return `\n\n\`\`\`\n${codeBlocks[idx]}\n\`\`\`\n\n`;
        });

        return text;
    }

    async convertSiteToMarkdown() {
        const manifestPath = path.join(__dirname, 'manifest.json');
        const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
        const sections = manifest.sections.slice().sort((a, b) => a.order - b.order);
        const context = createManuscriptContext();
        const body = sections
            .map((section) => injectPlaceholders(fs.readFileSync(path.join(__dirname, 'components', section.file), 'utf8'), context))
            .join('\n\n');

        const header = `# ${manifest.title}\n**${manifest.author}**\nVersion: ${manifest.version}\nFirst published: ${manifest.first_published} · Last updated: ${manifest.date}\nDOI: ${manifest.doi}\n\n---\n\n`;
        const markdown = header + this.htmlToMarkdown(body) + '\n';
        const versionOnly = manifest.version.replace(/\s*\([^)]+\)/, '');
        const outputPath = path.join(__dirname, '..', `F28-TEP-BH-${versionOnly}-${manifest.codename}.md`);
        fs.writeFileSync(outputPath, markdown, 'utf8');
        console.log(`Markdown saved to: ${outputPath}`);

        // Keep the shared collection archive (../manuscripts/) in sync
        try {
            const sharedArchiveDir = path.join(__dirname, '..', '..', 'manuscripts');
            if (fs.existsSync(sharedArchiveDir)) {
                const archiveName = path.basename(outputPath);
                const paperPrefix = archiveName.split('-')[0];
                for (const staleFile of fs.readdirSync(sharedArchiveDir)) {
                    if (staleFile !== archiveName && staleFile.endsWith('.md') && staleFile.startsWith(`${paperPrefix}-TEP`)) {
                        fs.rmSync(path.join(sharedArchiveDir, staleFile));
                    }
                }
                fs.copyFileSync(outputPath, path.join(sharedArchiveDir, archiveName));
                console.log(`Copied to shared archive: manuscripts/${archiveName}`);
            }
        } catch (archiveError) {
            console.warn(`Could not update shared manuscripts archive: ${archiveError.message}`);
        }
    }
}

if (require.main === module) {
    new HTMLToMarkdownConverter().convertSiteToMarkdown().catch((error) => {
        console.error(error);
        process.exit(1);
    });
}

module.exports = { HTMLToMarkdownConverter };
