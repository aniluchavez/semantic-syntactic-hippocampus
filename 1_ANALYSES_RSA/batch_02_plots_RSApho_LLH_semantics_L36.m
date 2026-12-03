%% Visualize RSA Decimation Scaling Results with Z-score
%% Xinyuan Yan
%% Plots RSA scaling with shuffle controls and Z-score

clear all; close all;
datapath = [pwd,filesep,'decimation_results_gpt2large_layer_36'];

%% ===================== LOAD RESULTS =====================
load([datapath,filesep,'decimation_scaling_results_semantic.mat']);
datapath = [pwd,filesep,'decimation_results_gpt2large_layer_36'];

%% ===================== PLOT SETTINGS =====================
% Colors
data_color = [0.2 0.4 0.8];        % Blue for real data
shuffle_color = [0.7 0.7 0.7];     % Gray for shuffle
shade_alpha = 0.3;                  % Transparency for shaded area

% Figure settings
fig_width = 500;
fig_height = 400;
font_size = 12;
line_width = 2;
marker_size = 8;

%% ===================== RSA SCALING PLOT (Spearman rho) =====================
if exist('RSA','var') && isfield(RSA,'sizes')
    fig1 = figure('Color','w','Position',[100 100 fig_width fig_height]);
    hold on;
    
    % Plot shuffle as shaded area (if exists)
    if isfield(RSA,'shuffle_mean') && isfield(RSA,'shuffle_ci95')
        x_fill = [RSA.sizes(:); flipud(RSA.sizes(:))];
        y_fill = [RSA.shuffle_ci95(:,1); flipud(RSA.shuffle_ci95(:,2))];
        fill(x_fill, y_fill, shuffle_color, ...
            'FaceAlpha', shade_alpha, 'EdgeColor', 'none');
        
        % Add shuffle mean line
        plot(RSA.sizes, RSA.shuffle_mean, '--', ...
            'Color', shuffle_color*0.7, 'LineWidth', 1.5);
    end
    
    % Plot real data with error bars (CI as shaded area)
    x_fill = [RSA.sizes(:); flipud(RSA.sizes(:))];
    y_fill = [RSA.rho_ci95(:,1); flipud(RSA.rho_ci95(:,2))];
    fill(x_fill, y_fill, data_color, ...
        'FaceAlpha', shade_alpha, 'EdgeColor', 'none');
    
    % Plot mean line with markers
    plot(RSA.sizes, RSA.rho_mean, '-o', ...
        'Color', data_color, 'LineWidth', line_width, ...
        'MarkerSize', marker_size, 'MarkerFaceColor', data_color);
    
    % Formatting
    xlabel('Number of neurons', 'FontSize', font_size);
    ylabel('Spearman \rho (GPT RDM vs Neural RDM)', 'FontSize', font_size);
    title('RSA Decimation Scaling', 'FontSize', font_size+2);
    
    if isfield(RSA,'shuffle_mean')
        legend({'Shuffle (95% CI)', 'Shuffle mean', 'Data (95% CI)', 'Data mean'}, ...
            'Location', 'southeast', 'FontSize', font_size-1);
    else
        legend({'Data (95% CI)', 'Data mean'}, ...
            'Location', 'southeast', 'FontSize', font_size-1);
    end
    
    set(gca, 'FontSize', font_size);
    box off;
    
    % Save
    print(fig1, [datapath,filesep,'RSA_scaling_rho_semantic.pdf'], '-dpdf', '-bestfit', '-r300');
  
    fprintf('RSA rho plot saved.\n');
end

%% ===================== RSA Z-SCORE PLOT =====================
if exist('RSA','var') && isfield(RSA,'sizes')
    
    % Calculate z-score
    if isfield(RSA,'shuffle_std')
        shuffle_std = RSA.shuffle_std;
    elseif isfield(RSA,'shuffle_all')
        % If all shuffle iterations saved: [n_sizes x n_shuffle]
        shuffle_std = std(RSA.shuffle_all, [], 2);
    elseif isfield(RSA,'shuffle_ci95')
        % Estimate std from 95% CI (CI width ≈ 3.92 * std)
        shuffle_std = (RSA.shuffle_ci95(:,2) - RSA.shuffle_ci95(:,1)) / 3.92;
    else
        error('Cannot compute z-score: no shuffle_std or shuffle_all found');
    end
    
    % Compute z-scores
    z_scores = (RSA.rho_mean(:) - RSA.shuffle_mean(:)) ./ shuffle_std(:);
    
    % Handle last point (full neurons) if std = 0
    if shuffle_std(end) == 0 || isnan(z_scores(end))
        warning('Last point has zero shuffle variance - using second-to-last std');
        z_scores(end) = (RSA.rho_mean(end) - RSA.shuffle_mean(end)) / shuffle_std(end-1);
    end
    
    fig2 = figure('Color','w','Position',[650 100 fig_width fig_height]);
    hold on;
    
    % Significance threshold lines
    yline(1.96, '--', 'Color', [0.8 0.8 0.8], 'LineWidth', 1.5);   % p < 0.05
    yline(3.29, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);   % p < 0.001
    
    % Plot z-scores
    plot(RSA.sizes, z_scores, '-o', ...
        'Color', data_color, 'LineWidth', line_width, ...
        'MarkerSize', marker_size, 'MarkerFaceColor', data_color);
    
    % Formatting
    xlabel('Number of neurons', 'FontSize', font_size);
    ylabel('Z-score (vs. shuffle null)', 'FontSize', font_size);
    title('RSA Effect Size', 'FontSize', font_size+2);
    
    % Add significance labels
    xlims = xlim;
    text(xlims(2)*0.75, 1.96+0.3, 'p < 0.05', 'FontSize', font_size-2, 'Color', [0.5 0.5 0.5]);
    text(xlims(2)*0.75, 3.29+0.3, 'p < 0.001', 'FontSize', font_size-2, 'Color', [0.5 0.5 0.5]);
    
    set(gca, 'FontSize', font_size);
    box off;
    
    % Save
    print(fig2, [datapath,filesep,'RSA_scaling_zscore_semantic.pdf'], '-dpdf', '-bestfit', '-r300');
 
    % Print summary statistics
    fprintf('\n========== RSA Z-SCORE SUMMARY ==========\n');
    fprintf('Neuron sizes tested: %s\n', mat2str(RSA.sizes));
    fprintf('Z-scores: %s\n', mat2str(round(z_scores', 2)));
    fprintf('Max Z-score: %.2f at %d neurons\n', max(z_scores), RSA.sizes(z_scores==max(z_scores)));
    fprintf('All points significant (Z > 1.96)? %s\n', mat2str(all(z_scores > 1.96)));
    fprintf('==========================================\n');
    
    fprintf('RSA z-score plot saved.\n');
end

%% ===================== COMBINED FIGURE (rho + Z-score) =====================
if exist('RSA','var') && isfield(RSA,'sizes')
    fig3 = figure('Color','w','Position',[100 500 fig_width*2+50 fig_height]);
    
    %% Subplot A: Spearman rho
    subplot(1,2,1);
    hold on;
    
    % Shuffle shaded area
    if isfield(RSA,'shuffle_mean') && isfield(RSA,'shuffle_ci95')
        x_fill = [RSA.sizes(:); flipud(RSA.sizes(:))];
        y_fill = [RSA.shuffle_ci95(:,1); flipud(RSA.shuffle_ci95(:,2))];
        fill(x_fill, y_fill, shuffle_color, ...
            'FaceAlpha', shade_alpha, 'EdgeColor', 'none');
        h_sh_line = plot(RSA.sizes, RSA.shuffle_mean, '--', ...
            'Color', shuffle_color*0.7, 'LineWidth', 1.5);
    end
    
    % Data shaded area
    x_fill = [RSA.sizes(:); flipud(RSA.sizes(:))];
    y_fill = [RSA.rho_ci95(:,1); flipud(RSA.rho_ci95(:,2))];
    fill(x_fill, y_fill, data_color, ...
        'FaceAlpha', shade_alpha, 'EdgeColor', 'none');
    
    % Data mean line
    h_data = plot(RSA.sizes, RSA.rho_mean, '-o', ...
        'Color', data_color, 'LineWidth', line_width, ...
        'MarkerSize', marker_size, 'MarkerFaceColor', data_color);
    
    xlabel('Number of neurons', 'FontSize', font_size);
    ylabel('Spearman \rho', 'FontSize', font_size);
    title('A. RSA (Spearman \rho)', 'FontSize', font_size+2, 'FontWeight', 'bold');
    
    if isfield(RSA,'shuffle_mean')
        legend([h_data, h_sh_line], {'Data', 'Shuffle'}, ...
            'Location', 'southeast', 'FontSize', font_size-1);
    end
    set(gca, 'FontSize', font_size);
    box off;
    
    %% Subplot B: Z-score
    subplot(1,2,2);
    hold on;
    
    % Significance threshold lines
    yline(1.96, '--', 'Color', [0.8 0.8 0.8], 'LineWidth', 1.5);
    yline(3.29, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);
    
    % Plot z-scores
    plot(RSA.sizes, z_scores, '-o', ...
        'Color', data_color, 'LineWidth', line_width, ...
        'MarkerSize', marker_size, 'MarkerFaceColor', data_color);
    
    xlabel('Number of neurons', 'FontSize', font_size);
    ylabel('Z-score', 'FontSize', font_size);
    title('B. Effect Size (Z-score)', 'FontSize', font_size+2, 'FontWeight', 'bold');
    
    % Add significance labels
    xlims = xlim;
    text(xlims(2)*0.70, 1.96+0.5, 'p < 0.05', 'FontSize', font_size-2, 'Color', [0.5 0.5 0.5]);
    text(xlims(2)*0.70, 3.29+0.5, 'p < 0.001', 'FontSize', font_size-2, 'Color', [0.5 0.5 0.5]);
    
    set(gca, 'FontSize', font_size);
    box off;
    
    % Save combined figure
    print(fig3, [datapath,filesep,'RSA_combined_rho_zscore_semantic.pdf'], '-dpdf', '-bestfit', '-r300');
  
    fprintf('Combined RSA plot saved.\n');
end
