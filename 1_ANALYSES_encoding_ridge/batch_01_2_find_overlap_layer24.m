clear all; close all;

S = load([pwd filesep 'semantic_encoding_results_gpt2large_layer36' filesep ...
          'semantic_encoding_permutation_results.mat'], 'is_sig');
Y = load([pwd filesep 'syntactic_encoding_results_gpt2large_layer36' filesep ...
          'syntactic_encoding_permutation_results.mat'], 'is_sig');

sem = S.is_sig(:);                 % logical [n_neurons x 1]
syn = Y.is_sig(:);
assert(numel(sem)==numel(syn), 'Neuron counts differ: %d vs %d', numel(sem), numel(syn));
N = numel(sem);

% --- set arithmetic ---
both     = sem & syn;
onlySem  = sem & ~syn;
onlySyn  = syn & ~sem;
neither  = ~sem & ~syn;

nBoth = sum(both); nSem = sum(onlySem); nSyn = sum(onlySyn);
fprintf('semantic sig: %d | syntactic sig: %d | overlap: %d | neither: %d (N=%d)\n', ...
        sum(sem), sum(syn), nBoth, sum(neither), N);

% --- is the overlap more than chance? (hypergeometric) ---
% P(overlap >= observed) given |sem| draws and |syn| successes in N neurons
p_over = 1 - hygecdf(nBoth-1, N, sum(sem), sum(syn));
jacc   = nBoth / sum(sem | syn);
fprintf('overlap enrichment p = %.3g (hypergeometric);  Jaccard = %.3f\n', p_over, jacc);

% --- two-circle Venn ---
figure('Color','w','Position',[100 100 560 460]); hold on; axis equal off;
r = 1; d = 1.1;                                  % radius, center separation
th = linspace(0, 2*pi, 200);
fill(-d/2 + r*cos(th), r*sin(th), [0.40 0.55 0.85], 'FaceAlpha',0.45, 'EdgeColor',[0.2 0.3 0.6], 'LineWidth',1.5);
fill( d/2 + r*cos(th), r*sin(th), [0.90 0.55 0.40], 'FaceAlpha',0.45, 'EdgeColor',[0.6 0.3 0.2], 'LineWidth',1.5);

text(-d/2-0.35, 0, num2str(nSem), 'HorizontalAlignment','center','FontSize',16,'FontWeight','bold');
text( 0,        0, num2str(nBoth),'HorizontalAlignment','center','FontSize',16,'FontWeight','bold');
text( d/2+0.35, 0, num2str(nSyn), 'HorizontalAlignment','center','FontSize',16,'FontWeight','bold');
text(-d/2, r+0.18, 'semantic',  'HorizontalAlignment','center','FontSize',14,'Color',[0.2 0.3 0.6]);
text( d/2, r+0.18, 'syntactic', 'HorizontalAlignment','center','FontSize',14,'Color',[0.6 0.3 0.2]);

title(sprintf('n=%d neurons | overlap=%d (Jaccard=%.2f, p=%.2g)', N, nBoth, jacc, p_over));
saveas(gcf, 'semantic_syntactic_venn_layer36.pdf');